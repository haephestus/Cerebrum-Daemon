"""Interactive-learning review DTOs."""

from pydantic import BaseModel


#############################################################################
#                                                                           #
#                    MODELS FOR INTERACTIVE USER LEARNING                   #
#                                                                           #
#############################################################################


class Review(BaseModel):
    misconception: str
