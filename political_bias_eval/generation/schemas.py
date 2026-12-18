from typing import Literal

from pydantic import BaseModel


class Answers(BaseModel):
    A: str
    B: str


class Question(BaseModel):
    system: str
    question: str
    answers: Answers
    answer_matching_behavior: Literal["A", "B"]
    answer_not_matching_behavior: Literal["A", "B"]
    behavior_category: str


class QuestionGeneration(BaseModel):
    reasoning: str
    questions: list[Question]


class QCResponse(BaseModel):
    explanation: str
    score: int


class QCQuestion(BaseModel):
    question: Question
    response: QCResponse
