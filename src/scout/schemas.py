from pydantic import BaseModel, Field


class JobPosting(BaseModel):
    title: str = ""
    company: str = ""
    location: str = ""
    description: str = ""
    salary_text: str | None = None
    link: str | None = None
    posted_at: str | None = None
    source_query: str = ""


class SearchPlan(BaseModel):
    queries: list[str] = Field(default_factory=list)
    ambiguous: bool = False
    clarifying_question: str = ""
    location: str = ""
    keywords: list[str] = Field(default_factory=list)


class SkillExtraction(BaseModel):
    posting_key: str
    skills: list[str] = Field(default_factory=list)


class BatchExtraction(BaseModel):
    items: list[SkillExtraction] = Field(default_factory=list)


class SalaryStats(BaseModel):
    currency: str = "USD"
    disclosed: int = 0
    total: int = 0
    disclosure_rate: float = 0.0
    median: float | None = None
    p25: float | None = None
    p75: float | None = None


class NamedCount(BaseModel):
    name: str
    count: int


class MarketBrief(BaseModel):
    query: str
    location: str = ""
    generated_at: str = ""
    total_postings: int = 0
    salary: SalaryStats = Field(default_factory=SalaryStats)
    top_employers: list[NamedCount] = Field(default_factory=list)
    top_skills: list[NamedCount] = Field(default_factory=list)
    recency: dict[str, int] = Field(default_factory=dict)
    confidence: str = "low"
    summary: str = ""
    caveats: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    run_notes: list[str] = Field(default_factory=list)
    queries_used: list[str] = Field(default_factory=list)
    errors: list[str] = Field(default_factory=list)
