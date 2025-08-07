import sys
sys.path.insert(0, '.')

from smolagents import Tool
from langchain.docstore.document import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.retrievers import BM25Retriever
from typing import *
from kernel_mas.src.utils import get_logger
import json
import os
from kernel_mas import DATABASE_PATH

logger = get_logger(__name__)

class RetrieverTool(Tool):
    name = "retriever"
    description = "Uses semantic search to retrieve the parts of CCE documentation that could be most relevant to answer your query."
    inputs = {
        "query": {
            "type": "string",
            "description": "The query to perform. This should be semantically close to your target documents. Use the affirmative form rather than a question.",
        }
    }
    output_type = "string"

    def __init__(self, doc_paths: List[str], split: bool=False, topk: int = 10, **kwargs):
        super().__init__(**kwargs)

        if not isinstance(doc_paths, list):
            logger.error("doc_paths must be a list!")
            raise Exception("doc_paths must be a list!")

        all_docs = []
        for doc_path in doc_paths:
            _, ext = os.path.splitext(doc_path)
            if ext != '.jsonl':
                raise Exception(f'Documents file should be a jsonl file, but received file extension is: {ext}')            
            with open(os.path.join(DATABASE_PATH, doc_path), 'r') as f:
                docs = [json.loads(line) for line in f]
            all_docs.extend(docs)

        source_docs = [
            Document(page_content=doc["text"])
            for doc in all_docs
        ]

        if split:
            self.knowledge_base = self._split_pages(source_docs, **kwargs)
        else:
            self.knowledge_base = source_docs

        # Initialize the retriever with our processed documents
        self.retriever = BM25Retriever.from_documents(
            self.knowledge_base, k=topk
        )

    def _split_pages(self, docs: Dict[str, str], **kwargs):
        """
        Splits text into smaller sized chunks
        """
        if "text" not in docs[0].keys():
            logger.error('The provided JSONL file should contain lines like with key "text": {"text": "document"}')
            raise Exception('The provided JSONL file should contain lines like with key "text": {"text": "document"}')

        chunk_size = kwargs.get("chunk_size", 500)
        chunk_overlap = kwargs.get("chunk_overlap", 50)
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,  # Characters per chunk
            chunk_overlap=chunk_overlap,  # Overlap between chunks to maintain context
            add_start_index=True,
            strip_whitespace=True,
            separators=["\n\n", "\n", ".", " ", ""],  # Priority order for splitting
        )
        docs_processed = text_splitter.split_documents(docs)

        logger.info(f"Knowledge base prepared with {len(docs_processed)} document chunks.")

        return docs_processed


    def forward(self, query: str) -> str:
        """Execute the retrieval based on the provided query."""

        if not isinstance(query, str):
            logger.error("Your search query must be a string")
            raise Exception("Your search query must be a string")

        # Retrieve relevant documents
        docs = self.retriever.invoke(query)

        # Format the retrieved documents for readability
        return "\nRetrieved documents:\n" + "".join(
            [
                f"\n\n===== Document {str(i)} =====\n" + doc.page_content
                for i, doc in enumerate(docs)
            ]
        )