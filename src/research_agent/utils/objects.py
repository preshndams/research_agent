from pydantic import BaseModel, Field
from typing import List

#creating analyst object
class Analyst(BaseModel):
    affiliation: str = Field(description="Primary affiliation of Analyst")
    name: str = Field(description="Name of Analyst")
    role: str = Field(description="Role of the analyst in the topic context")
    description: str = Field(description="Description of Analyst focus, motive and concerns")

    @property
    def persona(self) -> str:
        return f"Name: {self.name}\n Role: {self.role}\nAffiliation: {self.affiliation}\nDescription: {self.description}"


class Perspective(BaseModel):
    analysts: List[Analyst] = Field(description="List of analysts with their roles")

class SearchQuery(BaseModel):
    search_query: str = Field(description="Search query for retrieval")