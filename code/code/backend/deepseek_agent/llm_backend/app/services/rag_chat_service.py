import asyncio
import json
from typing import AsyncGenerator, Dict, List, Optional

from app.services.embedding_service import EmbeddingService
from app.services.llm_factory import LLMFactory


class RAGChatService:
    def __init__(self):
        self.embedding_service = EmbeddingService()

    def _build_sources(self, results: List[Dict]) -> List[Dict]:
        sources = []
        for item in results:
            metadata = item.get("metadata", {})
            source_label = metadata.get("source", "未知文件")
            if metadata.get("page"):
                source_label = f"{source_label} 第{metadata['page']}页"

            sources.append(
                {
                    "rank": item.get("rank"),
                    "source": source_label,
                    "similarity": item.get("similarity"),
                    "preview": item.get("content", "")[:180],
                }
            )
        return sources

    def _build_reference_text(self, sources: List[Dict]) -> str:
        if not sources:
            return ""

        lines = ["参考来源："]
        for source in sources:
            lines.append(
                f"[{source['rank']}] {source['source']}（相似度: {source['similarity']}）"
            )
        return "\n".join(lines)

    def _build_messages(self, query: str, retrieval_results: List[Dict]) -> List[Dict]:
        context_blocks = []
        for item in retrieval_results:
            metadata = item.get("metadata", {})
            source_name = metadata.get("source", "未知文件")
            source_page = f"第{metadata['page']}页" if metadata.get("page") else ""
            context_blocks.append(
                f"[片段 {item['rank']}] 来源: {source_name} {source_page}\n"
                f"内容: {item['content']}"
            )

        system_prompt = f"""你是一个文档问答助手。
你只能基于提供的文档片段回答问题，不要编造文档中没有的信息。
如果文档片段不足以回答问题，请明确说“我没有在已上传文档中找到足够信息”。
回答时尽量简洁、结构化。

文档片段如下：
{chr(10).join(context_blocks)}
"""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": query},
        ]

    async def answer_query(self, query: str, index_id: str) -> Dict:
        self.embedding_service.load_index(index_id)
        retrieval_results = await self.embedding_service.search(query, top_k=3)

        if not retrieval_results:
            return {
                "answer": "我没有在已上传文档中找到足够信息，请尝试换一种问法。",
                "sources": [],
                "retrieval_results": [],
            }

        llm_service = LLMFactory.create_chat_service()
        messages = self._build_messages(query, retrieval_results)
        answer_body = await llm_service.generate(messages)
        sources = self._build_sources(retrieval_results)
        reference_text = self._build_reference_text(sources)

        final_answer = answer_body.strip()
        if reference_text:
            final_answer = f"{final_answer}\n\n{reference_text}"

        return {
            "answer": final_answer,
            "sources": sources,
            "retrieval_results": retrieval_results,
        }

    async def generate_stream(
        self,
        messages: List[Dict[str, str]],
        index_id: str,
        user_id: Optional[int] = None,
        conversation_id: Optional[int] = None,
        on_complete=None,
    ) -> AsyncGenerator[str, None]:
        query = next(
            (msg["content"] for msg in reversed(messages) if msg["role"] == "user"),
            "",
        )
        result = await self.answer_query(query=query, index_id=index_id)

        yield f"data: {json.dumps({'type': 'rag_start'}, ensure_ascii=False)}\n\n"
        yield (
            f"data: {json.dumps({'type': 'rag_sources', 'sources': result['sources']}, ensure_ascii=False)}\n\n"
        )

        answer = result["answer"]
        for start in range(0, len(answer), 32):
            chunk = answer[start:start + 32]
            await asyncio.sleep(0.01)
            yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"

        if on_complete and user_id is not None and conversation_id is not None:
            await on_complete(user_id, conversation_id, messages, answer)
