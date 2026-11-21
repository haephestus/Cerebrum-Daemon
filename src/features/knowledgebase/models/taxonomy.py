"""Knowledge-base taxonomy DTOs (domain → subject → topic → subtopic)."""

from pydantic import BaseModel


class Subtopic(BaseModel):
    name: str
    description: str


class Topic(BaseModel):
    name: str
    subtopics: list[Subtopic] = []
    description: str | None = None

    def add_subtopic(self, subtopic_name: str, description: str):
        subtopic = Subtopic(name=subtopic_name, description=description)
        self.subtopics.append(subtopic)
        return subtopic


class Subject(BaseModel):
    name: str
    description: str
    topics: list[Topic] = []

    def add_topic(self, topic_name: str, description: str):
        topic = Topic(name=topic_name, description=description)
        self.topics.append(topic)
        return topic


class Domain(BaseModel):
    name: str
    description: str
    subjects: list[Subject] = []

    def add_subject(self, subject_name: str, description: str):
        subject = Subject(name=subject_name, description=description)
        self.subjects.append(subject)
        return subject


class KnowledgeBase(BaseModel):
    name: str
    description: str
    domains: list[Domain] = []

    def add_domain(self, domain_name: str, description: str):
        domain = Domain(name=domain_name, description=description)
        self.domains.append(domain)
        return domain
