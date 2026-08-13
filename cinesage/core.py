from typing import Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel

load_dotenv()
model = ChatMistralAI(model="mistral-small-2506")


class MovieInfo(BaseModel):
    title: str
    genre: str
    cast: list[str]
    director: Optional[str] = None
    summary: Optional[str] = None
    quick_summary: Optional[str] = None
    main_themes: Optional[list[str]] = None


parser = PydanticOutputParser(pydantic_object=MovieInfo)



prompt = ChatPromptTemplate.from_messages([
    ("system",
    """
Extract movie information from the paragraph
{format_instructions}
    """),
    ("human","{paragraph}")
])

para = input("Give your Paragraph")

final_prompt= prompt.invoke(
    {"paragraph":para,
     "format_instructions":parser.get_format_instructions()}
)

response = model.invoke(final_prompt)
print(response.content)