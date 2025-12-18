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
        #TODO:
        # 1. Set endpoint
        # 2. Create SentenceTransformer as model, model name is `all-MiniLM-L6-v2`
        # 3. Create cache, doct of str and MemoryCollection (it is imitation of cache, normally such cache should be set aside)
        # 4. Make `faiss.omp_set_num_threads(1)` (without this set up you won't be able to work in debug mode in `_deduplicate_fast` method

    @staticmethod
    async def _get_memory_file_path(dial_client: AsyncDial) -> str:
        """Get the path to the memory file in DIAL bucket."""
        app_path = await dial_client.my_appdata_home()
        return f"files/{(app_path / '__long-memories/data.json').as_posix()}"
        #TODO:
        # 2. Return string with path in such format: `files/{bucket_with_app_home}/__long-memories/data.json`
        #    The memories will persist in appdata for this agent in `__long-memories` folder and `data.json` file
        #    (You will be able to check it also in Chat UI in attachments)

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
        #TODO:
        # 3. Check cache: cache is dict of str and MemoryCollection, for the key we will use `memory file path` to make
        #    it simple. Such key will be unique for user and will allow to access memories across different
        #    conversations and only user can access them. In case if cache is present return its MemoryCollection.
        # ---
        # Below is logic when cache is not present:
        # 4. Open try-except block:
        #   - in try:
        #       - download file content
        #       - in response get content and decode it with 'utf-8'
        #       - load content with `json`
        #       - create MemoryCollection (it is pydentic model, use `model_validate` method)
        #   - in except:
        #       - create MemoryCollection (it will have empty memories, set up time for updated_at, more detailed take
        #         a look at MemoryCollection pydentic model and it Fields)
        # 5. Return created MemoryCollection

    async def _save_memories(self, api_key: str, memories: MemoryCollection):
        """Save memories to DIAL bucket and update cache."""
        client = AsyncDial(api_version="2025-01-01-preview", api_key=api_key, base_url=self.endpoint)
        file_path = await self._get_memory_file_path(client)
        memories.updated_at = datetime.now()
        json_memories = memories.model_dump_json()
        memories_bytes = json_memories.encode('utf-8')
        client.files.upload(url = file_path, file_bytes = memories_bytes)
        self.cache[str(file_path)] = memories


    async def add_memory(self, api_key: str, content: str, importance: float, category: str, topics: list[str]) -> str:
        """Add a new memory to storage."""
        memories = await self._load_memories(api_key)
        embedding = self.model.encode([content])[0].tolist()
        memory = Memory(
            embedding=embedding,
            data=MemoryData(id=int(datetime.now(UTC).timestamp()), topics=topics, importance=importance,content=content, category=category)
        )
        memories.append(memory)
        await self._save_memories(api_key, memories)
        return "Content was saved successfully"
        #TODO:
        # 1. Load memories
        # 2. Make encodings for content with embedding model.
        #    Hint: provide content as list, and after encoding get first result (encode wil return list) and convertit `tolist`
        # 3. Create Memory
        #    - for id use `int(datetime.now(UTC).timestamp())` it will provide time now as int, it will be super enough
        #      to avoid collisions. Also, we won't use id but we added it because maybe in future you will make enhanced
        #      version of long-term memory and after that it will be additional 'headache' to add such ids 😬
        # 4. Add to memories created memory
        # 5. Save memories (it is PUT request bzw, -> https://dialx.ai/dial_api#tag/Files/operation/uploadFile)
        # 6. Return information that content has benn successfully stored

    async def search_memories(self, api_key: str, query: str, top_k: int = 5) -> list[MemoryData]:
        """
        Search memories using semantic similarity.

        Returns:
            List of MemoryData objects (without embeddings)
        """
        collection: MemoryCollection = await self._load_memories(api_key)
        memories = collection.memories
        if not collection:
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

        #TODO:
        # 1. Load memories
        # 2. If they are empty return empty array
        # ---
        # 3. Check if they needs_deduplication, if yes then deduplicate_and_save (need to implements both of these methods)
        # 4. Make vector search (embeddings are part of memory)😈
        # 5. Return `top_k` MemoryData based on vector search

    def _needs_deduplication(self, collection: MemoryCollection) -> bool:
        """Check if deduplication is needed (>24 hours since last deduplication)."""
        if len(collection.memories) > 10 and (datetime.now(UTC) - collection.last_deduplicated_at) >  timedelta(hours=self.DEDUP_INTERVAL_HOURS):
            return True

        if len(collection.memories) > 10 and not(collection.last_deduplicated_at):
            return True

        return False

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
        #TODO:
        # 1. Make fast deduplication (need to implement)
        # 2. Update last_deduplicated_at as now
        # 3. Save deduplicated memories
        # 4. Return deduplicated collection

    def _deduplicate_fast(self, memories: list[Memory]) -> list[Memory]:
        """
        Fast deduplication using FAISS batch search with cosine similarity.

        Strategy:
        - Find k nearest neighbors for each memory using cosine similarity
        - Mark duplicates based on similarity threshold (cosine similarity > 0.75)
        - Keep memory with higher importance
        """
        if len(memories) <= 1:
            return memories

        # --- 1. Build embedding matrix ---
        vectors = np.array(
            [m.embedding for m in memories],
            dtype="float32"
        )

        # --- 2. Normalize for cosine similarity ---
        faiss.normalize_L2(vectors)

        d = vectors.shape[1]
        index = faiss.IndexFlatIP(d)
        index.add(vectors)

        n = len(memories)
        k = min(10, n)  # local neighborhood search

        # --- 3. Batch search (n queries against index) ---
        scores, neighbors = index.search(vectors, k)

        # --- 4. Deduplication logic ---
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
        #TODO:
        # 1. Create AsyncDial client
        # 2. Get memory file path
        # 3. Delete file
        # 4. Return info about successful memory deletion
