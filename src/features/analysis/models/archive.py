"""Analysis archive DTOs."""

from pydantic import BaseModel


#############################################################################
#                                                                           #
#                            LEARNING MODELS                                #
#                                                                           #
#############################################################################


#############################################################################
#                                                                           #
#                    ARCHIVEING AND CUNKING MODELS                          #
#                                                                           #
#############################################################################


# ---------------------------ARCHIVE MODELS---------------------------
class _AnalysedChunks(BaseModel):
    chunk_fingerprint: str
    chunk_index: str
    analysis: str


# not in use
class CachedChunkAnalysis(BaseModel):
    bubble_id: str
    note_id: str
    analyses: list[_AnalysedChunks]


class ArchivedNoteContent(BaseModel):
    version: float
    content: str


class ArchivedNote(BaseModel):
    note_id: str
    note_name: str
    versions: list[ArchivedNoteContent]
