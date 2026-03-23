from langgraph.types import Command
from kernel_mas_langgraph.src.tools import BaseTool
from kernel_mas_langgraph.src.utils import get_logger
from urllib.parse import urljoin
from langchain.tools import tool
from bs4 import BeautifulSoup
from requests.exceptions import RequestException
import requests
import re
import json

logger = get_logger(__name__)


class TritonLanguageTool(BaseTool):
    def __init__(self, **kwargs):
        super().__init__()

    def search(self, query: str) -> str:
        status, processed_query = self._text_preprocess(query)
        if not status:
            return processed_query
        try:
            resp = requests.get(
                "https://triton-lang.org/main/python-api/triton.language.html",
                timeout=5)
            soup = BeautifulSoup(resp.text, "html.parser")
            for link in soup.find_all("a", href=True):
                if link["href"].split("#")[-1] == processed_query:
                    full = urljoin(
                        "https://triton-lang.org/main/python-api/triton.language.html",
                        link["href"])
                    resp = requests.get(full, timeout=5)
                    soup2 = BeautifulSoup(resp.text, "html.parser")
                    articlebody = soup2.find('div', itemprop='articleBody')
                    result = articlebody.get_text()
                    return "\nRetrieved documents:\n" + result

            return "\nRetrieved documents:\n" + \
                f"Could not find any information for instruction: {processed_query}."

        except requests.exceptions.Timeout:
            return "The request timed out. Please try again later or check the URL."
        except RequestException as e:
            return f"Error fetching the webpage: {str(e)}"
        except Exception as e:
            return f"An unexpected error occurred: {str(e)}"

    @staticmethod
    def _text_preprocess(text: str) -> str:
        try:
            instruction = re.findall(
                r"Guide for instruction (.*?)(?:\.|$)", text)[-1]
        except IndexError:
            return False, "Provide your query for an instruction in format: Guide for instruction 'instruction name'"

        processed_query = "triton.language."
        processed_query += instruction.strip("'")

        return True, processed_query

    @property
    def tool_call(self):
        @tool(name_or_callable="triton_language_search", parse_docstring=True)
        def wrapped_tool_call(query: str) -> str | Command:
            """Visits the Triton language webpage and looks for the instruction guides \
               for a requested instruction in your query.

            Args:
                query: The query to perform. Your query must be like: Guide for instruction 'instruction name'.
                Instruction name MUST br raw name. For example, to search for 'tl.exp' \
                your query must be like Guide for instruction 'exp'.

            """
            message = self.search(query)

            return message

        return wrapped_tool_call


class HelionLanguageTool(BaseTool):
    def __init__(self, **kwargs):
        super().__init__()

    def search(self, query: str) -> str:
        status, processed_query = self._text_preprocess(query)
        if not status:
            return processed_query
        try:
            headers = {"User-Agent": "Mozilla/5.0"}
            resp = requests.get(
                "https://helionlang.com/api/index.html",
                headers=headers,
                timeout=5)
            soup = BeautifulSoup(resp.text, "html.parser")
            for link in soup.find_all("a", href=True):
                if link.text == processed_query:
                    full = urljoin(
                        "https://helionlang.com/api/index.html", link["href"])
                    resp = requests.get(full, timeout=5)
                    soup2 = BeautifulSoup(resp.text, "html.parser")
                    jsonld_script = soup2.find('script', type='application/ld+json')
                    content = json.loads(jsonld_script.get_text())
                    result = content.get('articleBody', '')

                    return "\nRetrieved documents:\n" + result

            return "\nRetrieved documents:\n" + \
                f"Could not find any information for instruction: {processed_query}."

        except requests.exceptions.Timeout:
            return "The request timed out. Please try again later or check the URL."
        except RequestException as e:
            return f"Error fetching the webpage: {str(e)}"
        except Exception as e:
            return f"An unexpected error occurred: {str(e)}"

    @staticmethod
    def _text_preprocess(text: str) -> str:
        try:
            instruction = re.findall(
                r"Guide for instruction (.*?)(?:\.|$)", text)[-1]
        except IndexError:
            return False, "Provide your query for an instruction in format: Guide for instruction 'instruction name'"

        processed_query = "helion.language."
        processed_query += instruction.strip("'")

        return True, processed_query

    @property
    def tool_call(self):
        @tool(name_or_callable="helion_language_search", parse_docstring=True)
        def wrapped_tool_call(query: str) -> str | Command:
            """Visits the Helion language webpage and looks for the instruction guides \
               for a requested instruction in your query.

            Args:
                query: The query to perform. Your query must be like: Guide for instruction 'instruction name'.
                Instruction name MUST br raw name. For example, to search for 'hl.tile' \
                your query must be like Guide for instruction 'tile'.

            """
            message = self.search(query)

            return message

        return wrapped_tool_call


if __name__ == "__main__":
    triton_tool = TritonLanguageTool()
    import os
    os.environ["REQUESTS_CA_BUNDLE"] = "/etc/ssl/certs/ca-certificates.crt"
    info = triton_tool.search(query="Guide for instruction 'ceil'")
    print(info)
