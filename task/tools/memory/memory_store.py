import os
os.environ['OMP_NUM_THREADS'] = '1'

import json
from datetime import datetime, UTC, timedelta
import numpy as np
import faiss
from aidial_client import AsyncDial
from sentence_transformers import SentenceTransformer

from task.tools.memory._models import Memory, MemoryData, MemoryCollection


class LongTermMemoryStore:
    """
    Manages long-term memory storage for users.

    Storage format: Single JSON file per user in DIAL bucket
    - File: {user_id}/long-memories.json
    - Caching: In-memory cache with conversation_id as key
    - Deduplication: O(n log n) using FAISS batch search
    """

    DEDUP_INTERVAL_HOURS = 24

    def __init__(self, endpoint: str):
        self.endpoint = endpoint
        self.model = SentenceTransformer(model_name_or_path="all-MiniLM-L6-v2")
        self.cache: dict[str, MemoryCollection] = {}
        faiss.omp_set_num_threads(1)

    @staticmethod
    async def _get_memory_file_path(dial_client: AsyncDial) -> str:
        """Get the path to the memory file in DIAL bucket."""
        app_path = await dial_client.my_appdata_home()
        return f"files/{(app_path / '__long-memories/data.json').as_posix()}"


    async def _load_memories(self, api_key: str) -> MemoryCollection:
        client = AsyncDial(api_version="2025-01-01-preview", api_key=api_key, base_url=self.endpoint)
        file_path = await self._get_memory_file_path(client)
        if self.cache.get(str(file_path)):
            return self.cache[str(file_path)]
        else:
            try:
                result = await client.files.download(file_path)
                decoded_content = result.content.decode("utf-8")
                content = json.loads(decoded_content)
                memory_collection = MemoryCollection.model_validate(content)
            except Exception as e:
                memory_collection = MemoryCollection()
            return memory_collection


    async def _save_memories(self, api_key: str, memories: MemoryCollection):
        """Save memories to DIAL bucket and update cache."""
        client = AsyncDial(api_version="2025-01-01-preview", api_key=api_key, base_url=self.endpoint)
        file_path = await self._get_memory_file_path(client)
        memories.updated_at = datetime.now()
        json_memories = memories.model_dump_json()
        memories_bytes = json_memories.encode('utf-8')
        await client.files.upload(url=file_path, file=memories_bytes)
        self.cache[str(file_path)] = memories


    async def add_memory(self, api_key: str, content: str, importance: float, category: str, topics: list[str]) -> str:
        """Add a new memory to storage."""
        memories = await self._load_memories(api_key)
        print(f"Loaded memories: {[memory.data for memory in memories.memories]}")
        embedding = self.model.encode([content])[0].tolist()
        memory = Memory(
            embedding=embedding,
            data=MemoryData(id=int(datetime.now(UTC).timestamp()), topics=topics, importance=importance,content=content, category=category)
        )
        memories.memories.append(memory)
        await self._save_memories(api_key, memories)
        return "Content was saved successfully"


    async def search_memories(self, api_key: str, query: str, top_k: int = 5) -> list[MemoryData]:
        """
        Search memories using semantic similarity.

        Returns:
            List of MemoryData objects (without embeddings)
        """
        collection: MemoryCollection = await self._load_memories(api_key)
        print(f"Loaded memories: {[memory.data for memory in collection.memories]}")
        memories = collection.memories
        if not memories:
            return []
        if self._needs_deduplication(collection):
            await self._deduplicate_and_save(api_key, collection)

        query_vector = self.model.encode([query])[0].astype("float32")

        memory_vectors = np.array(
            [memory.embedding for memory in memories],
            dtype="float32",
        )

        faiss.normalize_L2(memory_vectors)
        faiss.normalize_L2(query_vector.reshape(1, -1))

        index = faiss.IndexFlatIP(memory_vectors.shape[1])
        index.add(memory_vectors)

        scores, indices = index.search(query_vector.reshape(1, -1), top_k)

        results: list[MemoryData] = []
        for idx in indices[0]:
            memory = collection.memories[idx]
            results.append(memory.data)

        return results


    def _needs_deduplication(self, collection: MemoryCollection) -> bool:
        """Check if deduplication is needed (>24 hours since last deduplication)."""
        if len(collection.memories) <= 10:
            return False

        if collection.last_deduplicated_at is None:
            return True

        return (datetime.now(UTC) - collection.last_deduplicated_at) > timedelta(
            hours=self.DEDUP_INTERVAL_HOURS
        )

    async def _deduplicate_and_save(self, api_key: str, collection: MemoryCollection) -> MemoryCollection:
        """
        Deduplicate memories synchronously and save the result.
        Returns the updated collection.
        """
        deduplicated_memories = self._deduplicate_fast(collection.memories)
        collection.memories = deduplicated_memories
        collection.last_deduplicated_at = datetime.now(UTC)
        await self._save_memories(api_key, collection)
        return collection


    def _deduplicate_fast(self, memories: list[Memory]) -> list[Memory]:
        """
        Fast deduplication using FAISS batch search with cosine similarity.

        Strategy:
        - Find k nearest neighbors for each memory using cosine similarity
        - Mark duplicates based on similarity threshold (cosine similarity > 0.75)
        - Keep memory with higher importance
        """
        print(f"Deduplication process started: {memories}")
        if len(memories) <= 1:
            return memories

        vectors = np.array(
            [m.embedding for m in memories],
            dtype="float32"
        )

        faiss.normalize_L2(vectors)

        d = vectors.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(vectors)

        n = len(memories)
        k = min(10, n)

        scores, neighbors = index.search(vectors, k)

        removed = set()

        for i in range(n):
            if i in removed:
                continue

            for j_idx in range(1, k):
                j = neighbors[i][j_idx]
                score = scores[i][j_idx]

                if j == -1 or score < 0.75:
                    continue

                if j in removed:
                    continue

                if memories[i].data.importance >= memories[j].data.importance:
                    removed.add(j)
                else:
                    removed.add(i)
                    break

        print(f"Removed memories: {memories}")
        return [m for idx, m in enumerate(memories) if idx not in removed]

    async def delete_all_memories(self, api_key: str) -> str:
        """
        Delete all memories for the user.

        Removes the memory file from DIAL bucket and clears the cache
        for the current conversation.
        """
        client = AsyncDial(api_version="2025-01-01-preview", api_key=api_key, base_url=self.endpoint)
        file_path = self._get_memory_file_path(client)
        client.files.delete(file_path)
        return "Memory was deleted successfully"
