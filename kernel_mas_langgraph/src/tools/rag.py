import sys
sys.path.insert(0, '.')

from langchain_community.docstore.document import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_text_splitters import Language
from langchain_community.retrievers import BM25Retriever, TFIDFRetriever
from langchain_community.vectorstores import FAISS, DistanceStrategy
from langchain_huggingface import HuggingFaceEmbeddings
from typing import *
from kernel_mas_langgraph.src.utils import get_logger
import json
import os
from kernel_mas_langgraph import DATABASE_PATH
import re
import yaml
import time
from langchain.tools import tool
from kernel_mas_langgraph.src.tools import BaseTool

logger = get_logger(__name__)

class ExampleRetrieverTool(BaseTool):
    def __init__(self, doc_paths: List[str], split: bool=False,
                topk: int = 10, retriever: str = "bm25",
                language: str = None,
                tool_call_limit = 15,
                cooldown_limit = 40,
                **kwargs
                ):

        if not isinstance(doc_paths, list):
            logger.error("doc_paths must be a list!")
            raise Exception("doc_paths must be a list!")
    
        if "vector_instructions.yaml" in doc_paths:
            logger.error("vector_instructions.yaml must be used with InstructionRetrieverTool!")
            raise Exception("vector_instructions.yaml must be used with InstructionRetrieverTool!")

        all_docs = []
        for doc_path in doc_paths:
            _, ext = os.path.splitext(doc_path)
            if ext != '.jsonl':
                raise Exception(f'Documents file should be a jsonl file, but received file extension is: {ext}')            
            with open(os.path.join(DATABASE_PATH, doc_path), 'r') as f:
                docs = [json.loads(line) for line in f]
            if "text" not in docs[0].keys():
                logger.error('The provided JSONL file should contain lines like with key "text": {"text": "document"}')
                raise Exception('The provided JSONL file should contain lines like with key "text": {"text": "document"}')
            all_docs.extend(docs)

        source_docs = [
            Document(page_content=doc["text"])
            for doc in all_docs
        ]
        if split:
            knowledge_base = self._split_pages(source_docs, language, **kwargs)
        else:
            knowledge_base = source_docs

        # Initialize the retriever with our processed documents
        if retriever == "bm25": 
            self.retriever = BM25Retriever.from_documents(knowledge_base, k=topk)
        elif retriever == "tfidf": 
            self.retriever = TFIDFRetriever.from_documents(knowledge_base, k=topk)
        elif retriever == "vector":
            encode_kwargs = {
                "batch_size": 32,
                # "prompt": "Tell me what kind of operations are used in this code?",
                "normalize_embeddings": True,
            } 
            query_encode_kwargs = {
                "batch_size": 32,
                # "prompt": "Tell me what this query is looking for?",
                "normalize_embeddings": True,
            }             
            embedding = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2",
                model_kwargs = {'device': 'cpu'},
                encode_kwargs=encode_kwargs,
                query_encode_kwargs=query_encode_kwargs,
                show_progress=True
                )
            texts = [doc.page_content for doc in knowledge_base]
            faiss_vectorstore = FAISS.from_texts(
                texts, embedding, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
            )
            self.retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": topk, "search_type": "mmr"})
        elif retriever == "ensemble":
            bm25_retriever = BM25Retriever.from_documents(knowledge_base, k=topk)

            encode_kwargs = {
                "batch_size": 32,
                # "prompt": "Tell me what kind of operations are used in this code?",
                "normalize_embeddings": True,
            } 
            query_encode_kwargs = {
                "batch_size": 32,
                # "prompt": "Tell me what this query is looking for?",
                "normalize_embeddings": True,
            }             
            embedding = HuggingFaceEmbeddings(
                model_name="sentence-transformers/all-MiniLM-L6-v2", # all_MiniLM-L6-v2 works pretty well. We can try BAAI/bge_base_en as well
                model_kwargs = {'device': 'cpu'},
                encode_kwargs=encode_kwargs,
                query_encode_kwargs=query_encode_kwargs,
                show_progress=True
                )
            texts = [doc.page_content for doc in knowledge_base]
            faiss_vectorstore = FAISS.from_texts(
                texts, embedding, distance_strategy=DistanceStrategy.MAX_INNER_PRODUCT
            )
            faiss_retriever = faiss_vectorstore.as_retriever(search_kwargs={"k": topk, "search_type": "mmr"})

            # initialize the ensemble retriever
            self.retriever = EnsembleRetriever(
                retrievers=[bm25_retriever, faiss_retriever], weights=[0.2, 0.8]
            )

        else:
            raise NotImplementedError
        
        self.topk = topk
        self.tool_calls = 0
        self.tool_call_limit = tool_call_limit
        self.cooldown_limit = cooldown_limit
        self.cooldown_start = None
        
    def _split_pages(self, docs: List[Document], language: str = None, **kwargs):
        """
        Splits text into smaller sized chunks
        """

        chunk_size = kwargs.get("chunk_size", 4000)
        chunk_overlap = kwargs.get("chunk_overlap", 200)
        if language:
            text_splitter = RecursiveCharacterTextSplitter.from_language(
                language=language,
                chunk_size=chunk_size,  # Characters per chunk
                chunk_overlap=chunk_overlap,  # Overlap between chunks to maintain context
                add_start_index=True,
                strip_whitespace=True,
            )
        else:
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

    def _retrieve(self, query: str) -> str:
        """Execute the retrieval based on the provided query."""

        time_now = time.time()
        if self.cooldown_start:
            time_diff = time_now - self.cooldown_start 
            if time_diff >= self.cooldown_limit:
                self.tool_calls = 0
                self.cooldown_start = None
        if self.tool_calls > self.tool_call_limit:
            if self.cooldown_start is None:
                self.cooldown_start = time.time()
            return "TOOL_LIMIT_REACHED"

        self.tool_calls += 1
        if not isinstance(query, str):
            logger.error("Your search query must be a string")
            raise Exception("Your search query must be a string")

        # Retrieve relevant documents
        docs = self.retriever.invoke(query)

        # if isinstance(self.retriever, EnsembleRetriever):
        #     docs = docs[:self.topk]

        # Format the retrieved documents for readability
        return "\nRetrieved documents:\n" + "".join(
            [
                f"\n\n===== Document {str(i)} =====\n" + doc.page_content
                for i, doc in enumerate(docs)
            ]
        )

    @property
    def tool_call(self):
        @tool(name_or_callable='example_retriever', parse_docstring=True)
        def wrapped_tool_call(query: str) -> str:
            """
            Uses semantic search to retrieve the example cce kernels that could be most relevant to answer your query.
            
            Args:
                query: The query to perform. This should be semantically close to your target information. Use the affirmative form rather than a question.
            """
            return self._retrieve(query)

        return wrapped_tool_call
    

class HostRetrieverTool(ExampleRetrieverTool):
    def __init__(self, doc_paths, split = False, topk = 10, retriever = "bm25", language = None, **kwargs):
        super().__init__(doc_paths, split, topk, retriever, language, **kwargs)

    @property
    def tool_call(self):
        @tool(name_or_callable='host_retriever', parse_docstring=True)
        def wrapped_tool_call(query: str) -> str:
            """
            Uses semantic search to retrieve template host codes that could be most relevant to answer your query.
            
            Args:
                query: The query to perform. This should be semantically close to your target information. Use the affirmative form rather than a question.
            """
            return self._retrieve(query)

        return wrapped_tool_call
    
class InstructionRetrieverTool(BaseTool):
    def __init__(self, doc_path: str,
                cooldown_limit = 60, 
                tool_call_limit = 5,
                **kwargs
                ):
        
        _, ext = os.path.splitext(doc_path)
        if ext != '.yaml':
            raise Exception(f'Documents file should be a yaml file, but received file extension is: {ext}')   
        inst_path = os.path.join(DATABASE_PATH, f"{doc_path}")
        if not os.path.exists(inst_path):
            logger.error(f"Could not find instruction database in: {inst_path}")
            raise Exception(f"Could not find instruction database in: {inst_path}")
        
        with open(inst_path, 'r') as f:
            docs = yaml.safe_load(f)

        # Initialize the retriever with our processed documents
        self.retriever = docs
        self.tool_calls = 0
        self.tool_call_limit = tool_call_limit
        self.cooldown_limit = cooldown_limit
        self.cooldown_start = None

    def _retrieve(self, query: str) -> str:
        """Execute the retrieval based on the provided query."""

        time_now = time.time()
        if self.cooldown_start:
            time_diff = time_now - self.cooldown_start 
            if time_diff >= self.cooldown_limit:
                self.tool_calls = 0
                self.cooldown_start = None
        if self.tool_calls > self.tool_call_limit:
            if self.cooldown_start is None:
                self.cooldown_start = time.time()
            return "TOOL_LIMIT_REACHED"

        self.tool_calls += 1
        if not isinstance(query, str):
            logger.error("Your search query must be a string")
            raise Exception("Your search query must be a string")

        # Retrieve relevant documents
        instruction = self._text_preprocess(query)
        if instruction == "all":
            docs = list(self.retriever.values())
        else:
            docs = [self.retriever.get(instruction, None)]

        if docs == [None]:
            return "\nRetrieved documents:\n" + f"Could not find any information for instruction: {instruction}."

        # Format the retrieved documents for readability
        return "\nRetrieved documents:\n" + "".join(
            [
                f"\n\n===== Document {str(i)} =====\n" + doc
                for i, doc in enumerate(docs)
            ]
        )
    
    @staticmethod
    def _text_preprocess(text: str) -> str:
        try:
            instruction = re.findall(r"Guide for instruction (.*?)(?:\.|$)", text)[-1]
        except IndexError:
            logger.error("Provide your query for an instruction in format: Guide for instruction 'instruction name'")
            raise Exception("Provide your query for an instruction in format: Guide for instruction 'instruction name'")

        instruction = instruction.strip("'")

        return instruction
    
    @property
    def tool_call(self):
        @tool(name_or_callable='instruction_retriever', parse_docstring=True)
        def wrapped_tool_call(query: str) -> str:
            """
            Uses semantic search to retrieve the instruction guides for a requested instruction in your query.
            
            Args:
                query: The query to perform. Your query must be like: Guide for instruction 'instruction name'.
            """
            return self._retrieve(query)

        return wrapped_tool_call

if __name__ == "__main__":
    rag_tool = ExampleRetrieverTool(['/home/s00929845/Codes/t-llm-compiler/kernel_mas/database/optimizer_cce_kernels.jsonl'],
                                language='cpp', retriever='vector',
                                chunk_size=500, 
                                chunk_overlap=20,
                                split=True, topk=3)
    information = rag_tool.tool_call.invoke({"query": "example for matrix multiplication"})
    print(information)
