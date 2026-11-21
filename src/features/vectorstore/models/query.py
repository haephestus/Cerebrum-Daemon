"""Retrieval query DTOs."""

from pydantic import BaseModel


#############################################################################
#                                                                           #
#                        MODELS NEEDED FOR RAG                              #
#                                                                           #
#############################################################################


class Subquery(BaseModel):
    text: str
    domain: str | None = None
    subject: str | None = None


class TranslatedQuery(BaseModel):
    rewritten: str
    domain: list[str] | str = ""
    subject: str | list[str] = ""
    subqueries: list[Subquery]
