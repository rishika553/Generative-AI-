import streamlit as st
from typing import Optional

from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, ValidationError

load_dotenv()

st.set_page_config(page_title="Movie Info Extractor", page_icon="🎬", layout="centered")


class MovieInfo(BaseModel):
    title: str
    genre: str
    cast: list[str]
    director: Optional[str] = None
    summary: Optional[str] = None
    quick_summary: Optional[str] = None
    main_themes: Optional[list[str]] = None


@st.cache_resource
def get_model():
    return ChatMistralAI(model="mistral-small-2506")


@st.cache_resource
def get_parser():
    return PydanticOutputParser(pydantic_object=MovieInfo)


def build_prompt():
    return ChatPromptTemplate.from_messages([
        (
            "system",
            """
Extract movie information from the paragraph
{format_instructions}
            """,
        ),
        ("human", "{paragraph}"),
    ])


st.title("🎬 Movie Info Extractor")
st.write(
    "Paste a paragraph describing a movie, and this app will use Mistral "
    "(via LangChain) to extract structured information from it."
)

paragraph = st.text_area(
    "Paragraph",
    height=200,
    placeholder="e.g. Inception is a 2010 sci-fi thriller directed by Christopher Nolan, "
                "starring Leonardo DiCaprio, Joseph Gordon-Levitt, and Elliot Page...",
)

extract_clicked = st.button("Extract Movie Info", type="primary", disabled=not paragraph.strip())

if extract_clicked:
    try:
        with st.spinner("Calling the model..."):
            model = get_model()
            parser = get_parser()
            prompt = build_prompt()

            final_prompt = prompt.invoke(
                {
                    "paragraph": paragraph,
                    "format_instructions": parser.get_format_instructions(),
                }
            )
            response = model.invoke(final_prompt)

            try:
                movie_info = parser.parse(response.content)
            except (ValidationError, Exception) as parse_err:
                movie_info = None
                st.warning(
                    f"Couldn't fully parse the response into structured data ({parse_err}). "
                    "Showing raw model output below instead."
                )

        if movie_info is not None:
            st.success("Extraction complete!")

            st.subheader(movie_info.title)
            st.markdown(f"**Genre:** {movie_info.genre}")

            if movie_info.director:
                st.markdown(f"**Director:** {movie_info.director}")

            if movie_info.cast:
                st.markdown(f"**Cast:** {', '.join(movie_info.cast)}")

            if movie_info.quick_summary:
                st.markdown("**Quick Summary**")
                st.write(movie_info.quick_summary)

            if movie_info.summary:
                with st.expander("Full Summary"):
                    st.write(movie_info.summary)

            if movie_info.main_themes:
                st.markdown("**Main Themes**")
                st.write(", ".join(movie_info.main_themes))

            with st.expander("Raw structured JSON"):
                st.json(movie_info.model_dump())
        else:
            st.subheader("Raw model output")
            st.code(response.content)

    except Exception as e:
        st.error(f"Something went wrong: {e}")

st.divider()
st.caption(
    "Requires a `MISTRAL_API_KEY` (and any other needed vars) in a `.env` file "
    "in the same directory as this app."
)