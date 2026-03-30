from typing import Dict, List
import hashlib
import json
from pathlib import Path

import faiss
import PyPDF2
from docx import Document
from sentence_transformers import SentenceTransformer


class EmbeddingService:
    def __init__(self):
        # 使用多语言模型，便于处理中文客服和文档问答场景。
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self.index_dir = Path("indexes")
        self.index_dir.mkdir(exist_ok=True)

        self.dimension = 384
        self.current_index = None
        self.current_documents: Dict[str, Dict] = {}

    def _create_index(self) -> faiss.IndexFlatL2:
        return faiss.IndexFlatL2(self.dimension)

    def _chunk_text(self, text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
        normalized = " ".join((text or "").split())
        if not normalized:
            return []

        if len(normalized) <= chunk_size:
            return [normalized]

        chunks = []
        step = max(chunk_size - overlap, 1)
        for start in range(0, len(normalized), step):
            chunk = normalized[start:start + chunk_size].strip()
            if chunk:
                chunks.append(chunk)
        return chunks

    def _extract_pdf_chunks(self, file_path: str) -> List[Dict]:
        chunks = []
        with open(file_path, "rb") as file_handle:
            pdf_reader = PyPDF2.PdfReader(file_handle)
            for page_number, page in enumerate(pdf_reader.pages, start=1):
                page_text = page.extract_text() or ""
                for piece_index, piece in enumerate(self._chunk_text(page_text), start=1):
                    chunks.append(
                        {
                            "text": piece,
                            "metadata": {
                                "page": page_number,
                                "chunk": piece_index,
                                "source": file_path,
                                "source_type": "pdf",
                            },
                        }
                    )
        return chunks

    def _extract_docx_chunks(self, file_path: str) -> List[Dict]:
        document = Document(file_path)
        text = "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())
        chunks = []
        for piece_index, piece in enumerate(self._chunk_text(text), start=1):
            chunks.append(
                {
                    "text": piece,
                    "metadata": {
                        "chunk": piece_index,
                        "source": file_path,
                        "source_type": "docx",
                    },
                }
            )
        return chunks

    def _extract_text_file_chunks(self, file_path: str) -> List[Dict]:
        text = Path(file_path).read_text(encoding="utf-8", errors="ignore")
        chunks = []
        for piece_index, piece in enumerate(self._chunk_text(text), start=1):
            chunks.append(
                {
                    "text": piece,
                    "metadata": {
                        "chunk": piece_index,
                        "source": file_path,
                        "source_type": "text",
                    },
                }
            )
        return chunks

    def _extract_chunks(self, file_path: str) -> List[Dict]:
        suffix = Path(file_path).suffix.lower()
        if suffix == ".pdf":
            return self._extract_pdf_chunks(file_path)
        if suffix == ".docx":
            return self._extract_docx_chunks(file_path)
        if suffix in {".txt", ".md"}:
            return self._extract_text_file_chunks(file_path)
        raise ValueError(f"暂不支持的文件类型: {suffix}")

    async def create_embeddings(self, file_path: str, index_dir: str | None = None) -> Dict:
        try:
            if index_dir:
                self.index_dir = Path(index_dir)
                self.index_dir.mkdir(parents=True, exist_ok=True)

            extracted_chunks = self._extract_chunks(file_path)
            if not extracted_chunks:
                raise ValueError("文件中没有可用的文本内容")

            index = self._create_index()
            vectors = self.model.encode(
                [item["text"] for item in extracted_chunks],
                convert_to_tensor=False,
            ).astype("float32")
            index.add(vectors)

            file_hash = hashlib.md5(file_path.encode()).hexdigest()
            index_id = f"index_{file_hash}"

            documents = {}
            for idx, item in enumerate(extracted_chunks):
                documents[str(idx)] = {
                    "text": item["text"],
                    "metadata": item["metadata"],
                }

            self._save_index(file_hash, index, documents)

            return {
                "status": "success",
                "index_id": index_id,
                "chunks": len(extracted_chunks),
                "source_type": Path(file_path).suffix.lower().lstrip("."),
            }
        except Exception as exc:
            raise Exception(f"创建向量失败: {str(exc)}")

    def _save_index(self, file_id: str, index: faiss.Index, documents: dict):
        try:
            index_path = self.index_dir / f"index_{file_id}.bin"
            docs_path = self.index_dir / f"docs_{file_id}.json"

            faiss.write_index(index, str(index_path))
            with open(docs_path, "w", encoding="utf-8") as file_handle:
                json.dump(documents, file_handle, ensure_ascii=False, indent=2)
        except Exception as exc:
            raise Exception(f"保存索引失败: {str(exc)}")

    def load_index(self, index_id: str):
        try:
            index_path = self.index_dir / f"{index_id}.bin"
            docs_path = self.index_dir / f"docs_{index_id.replace('index_', '')}.json"

            if not index_path.exists() or not docs_path.exists():
                raise FileNotFoundError(f"找不到索引文件: {index_id}")

            self.current_index = faiss.read_index(str(index_path))
            if self.current_index.d != self.dimension:
                raise ValueError(
                    f"索引维度不匹配: 期望 {self.dimension}, 实际 {self.current_index.d}"
                )

            with open(docs_path, "r", encoding="utf-8") as file_handle:
                self.current_documents = json.load(file_handle)

            if not self.current_documents:
                raise ValueError("文档数据为空")
        except Exception as exc:
            self.current_index = None
            self.current_documents = {}
            raise Exception(f"加载索引失败: {str(exc)}")

    async def search(self, query: str, top_k: int = 3) -> List[dict]:
        try:
            if not self.current_index:
                raise Exception("未加载索引")

            query_vector = self.model.encode([query], convert_to_tensor=False).astype("float32")
            distances, indices = self.current_index.search(query_vector, top_k)

            results = []
            for rank, raw_index in enumerate(indices[0], start=1):
                idx_str = str(int(raw_index))
                if idx_str in self.current_documents:
                    distance = float(distances[0][rank - 1])
                    results.append(
                        {
                            "rank": rank,
                            "score": distance,
                            "similarity": round(1 / (1 + distance), 4),
                            "content": self.current_documents[idx_str]["text"],
                            "metadata": self.current_documents[idx_str]["metadata"],
                        }
                    )

            return results
        except Exception as exc:
            raise Exception(f"搜索失败: {str(exc)}")
