import mimetypes
from pathlib import Path
from typing import Dict, Any

from app.core.logger import get_logger
from app.services.embedding_service import EmbeddingService

logger = get_logger(service="indexing")


class IndexingService:
    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.supported_types = {
            "application/pdf",
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "text/plain",
            "text/markdown",
        }

    def _get_file_type(self, file_path: str) -> str:
        mime_type, _ = mimetypes.guess_type(file_path)
        return mime_type or "application/octet-stream"

    async def process_file(self, file_info: Dict[str, Any]) -> Dict[str, Any]:
        try:
            file_path = file_info["path"]
            file_type = self._get_file_type(file_path)
            user_id = file_info.get("user_id", 0)

            logger.info(f"开始处理文件: {file_path}, 类型: {file_type}, 用户ID: {user_id}")

            if file_type not in self.supported_types:
                raise ValueError(f"暂不支持该文件类型: {file_type}")

            index_result = await self.embedding_service.create_embeddings(file_path=file_path)

            return {
                "status": "success",
                "user_id": user_id,
                "file_type": file_type,
                "original_file_path": file_path,
                "index_id": index_result["index_id"],
                "chunks": index_result["chunks"],
                "retrieval_strategy": "faiss_local",
                "source_type": index_result["source_type"],
            }
        except Exception as exc:
            logger.error(f"处理文件时发生错误: {str(exc)}", exc_info=True)
            return {
                "file_path": file_info.get("path", ""),
                "status": "error",
                "error": str(exc),
            }

    async def process_directory(self, directory_path: str, user_id: int = 0) -> Dict[str, Any]:
        results = []
        directory = Path(directory_path)
        for file_path in directory.rglob("*"):
            if file_path.is_file():
                result = await self.process_file(
                    {
                        "path": str(file_path),
                        "original_name": file_path.name,
                        "user_id": user_id,
                    }
                )
                results.append(result)

        return {
            "status": "success",
            "processed_files": len(results),
            "results": results,
        }
