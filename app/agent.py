"""
Stateful tool-using career assistant with conversation memory.

Features:
- Session-based conversation history
- Tool calling: search_jobs, compare_resume_gap, save_application_status
- Structured Pydantic inputs/outputs for each tool
- Graceful error handling for missing jobs/DB errors
"""

import json
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Optional, Union

from openai import AsyncOpenAI
from pydantic import BaseModel, Field
from sqlalchemy import select, and_
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import settings
from app.db import engine
from app.models import Application, ApplicationStatus, Conversation, Job
from app.schemas import (
    AgentChatRequest,
    AgentChatResponse,
    AgentToolCall,
    JobSearchResult,
    SearchFilters,
    JobType,
    ExperienceLevel,
    JobSource,
)
from app.search import HybridSearchService, generate_query_embedding, search_jobs


# ──────────────────────────────────────────────────────────────────────────────
# Tool Schemas
# ──────────────────────────────────────────────────────────────────────────────

class SearchJobsArgs(BaseModel):
    """Arguments for search_jobs tool."""
    query: str = Field(..., description="Natural language search query")
    min_stipend: Optional[int] = Field(None, description="Minimum monthly stipend in USD cents")
    remote_only: Optional[bool] = Field(None, description="Filter to remote-only positions")
    skills: Optional[List[str]] = Field(None, description="Required skills to match")
    limit: int = Field(10, ge=1, le=50, description="Maximum results to return")


class SearchJobsResult(BaseModel):
    """Result from search_jobs tool."""
    jobs: List[JobSearchResult]
    query: str
    total_found: int


class CompareResumeGapArgs(BaseModel):
    """Arguments for compare_resume_gap tool."""
    resume_text: str = Field(..., min_length=50, description="Full resume text")
    job_id: Optional[uuid.UUID] = Field(None, description="Specific job ID to compare against")
    job_query: Optional[str] = Field(None, description="Alternative: search query to find relevant job")


class SkillGap(BaseModel):
    """Individual skill gap."""
    skill: str
    importance: str = Field(..., description="critical, important, or nice-to-have")
    suggestion: str = Field(..., description="How to acquire or highlight this skill")


class CompareResumeGapResult(BaseModel):
    """Result from compare_resume_gap tool."""
    matching_skills: List[str]
    missing_skills: List[SkillGap]
    experience_match: str = Field(..., description="Matches, partial, or gaps")
    overall_fit: str = Field(..., description="excellent, good, fair, poor")
    recommendations: List[str]


class SaveApplicationArgs(BaseModel):
    """Arguments for save_application_status tool."""
    job_id: uuid.UUID = Field(..., description="Job ID to save application for")
    status: str = Field(..., description="Application status: saved, applied, interviewing, offer, rejected, withdrawn")
    notes: Optional[str] = Field(None, description="Optional notes about the application")


class SaveApplicationResult(BaseModel):
    """Result from save_application_status tool."""
    success: bool
    application_id: Optional[uuid.UUID] = None
    message: str


# ──────────────────────────────────────────────────────────────────────────────
# Tool Implementations
# ──────────────────────────────────────────────────────────────────────────────

class CareerTools:
    """Collection of tools the career assistant can use."""

    def __init__(self, session: AsyncSession, user_id: Optional[uuid.UUID] = None):
        self.session = session
        self.user_id = user_id

    async def search_jobs(self, args: SearchJobsArgs) -> SearchJobsResult:
        """Search for jobs matching criteria."""
        try:
            # Build filters
            filters = SearchFilters(
                is_remote=args.remote_only,
                stipend_min=args.min_stipend,
                skills=args.skills,
            )

            # Generate query embedding
            query_embedding = await generate_query_embedding(args.query)

            # Execute search
            jobs = await search_jobs(
                session=self.session,
                query=args.query,
                query_embedding=query_embedding,
                filters=filters,
                top_k=args.limit,
            )

            return SearchJobsResult(
                jobs=jobs,
                query=args.query,
                total_found=len(jobs),
            )

        except Exception as e:
            return SearchJobsResult(
                jobs=[],
                query=args.query,
                total_found=0,
            )

    async def compare_resume_gap(self, args: CompareResumeGapArgs) -> CompareResumeGapResult:
        """Compare resume against a job to identify skill gaps."""
        try:
            # Determine which job to compare against
            job = None

            if args.job_id:
                # Fetch specific job
                stmt = select(Job).where(Job.id == args.job_id)
                result = await self.session.execute(stmt)
                job = result.scalar_one_or_none()

                if not job:
                    return CompareResumeGapResult(
                        matching_skills=[],
                        missing_skills=[SkillGap(
                            skill="Job not found",
                            importance="critical",
                            suggestion=f"No job found with ID {args.job_id}"
                        )],
                        experience_match="unknown",
                        overall_fit="poor",
                        recommendations=["Verify the job ID is correct"],
                    )
            elif args.job_query:
                # Search for relevant job
                query_embedding = await generate_query_embedding(args.job_query)
                job_results = await search_jobs(
                    session=self.session,
                    query=args.job_query,
                    query_embedding=query_embedding,
                    top_k=1,
                )

                if not job_results:
                    return CompareResumeGapResult(
                        matching_skills=[],
                        missing_skills=[SkillGap(
                            skill="No matching job found",
                            importance="critical",
                            suggestion="Try a different search query"
                        )],
                        experience_match="unknown",
                        overall_fit="poor",
                        recommendations=["Broaden your search criteria"],
                    )

                # Fetch the actual Job object from database
                job_id = job_results[0].id
                stmt = select(Job).where(Job.id == job_id)
                result = await self.session.execute(stmt)
                job = result.scalar_one_or_none()

                if not job:
                    return CompareResumeGapResult(
                        matching_skills=[],
                        missing_skills=[SkillGap(
                            skill="Job not found in database",
                            importance="critical",
                            suggestion="Try a different search query"
                        )],
                        experience_match="unknown",
                        overall_fit="poor",
                        recommendations=["Broaden your search criteria"],
                    )
            else:
                return CompareResumeGapResult(
                    matching_skills=[],
                    missing_skills=[SkillGap(
                        skill="No job specified",
                        importance="critical",
                        suggestion="Provide either job_id or job_query"
                    )],
                    experience_match="unknown",
                    overall_fit="poor",
                    recommendations=["Specify a job to compare against"],
                )

            # Extract skills from resume
            resume_skills = self._extract_skills_from_text(args.resume_text)
            job_skills = set(s.lower() for s in job.skills) if job.skills else set()

            # Matching skills
            matching = resume_skills & job_skills

            # Missing skills
            missing = job_skills - resume_skills

            # Categorize missing skills by importance
            missing_gaps = []
            critical_skills = {"python", "sql", "git", "aws", "kubernetes", "docker", "react"}
            for skill in sorted(missing):
                if skill in critical_skills:
                    importance = "critical"
                elif skill in {"typescript", "pytorch", "tensorflow", "postgresql", "mongodb"}:
                    importance = "important"
                else:
                    importance = "nice-to-have"

                missing_gaps.append(SkillGap(
                    skill=skill,
                    importance=importance,
                    suggestion=self._get_skill_suggestion(skill, importance),
                ))

            # Experience match
            exp_match = self._assess_experience_match(args.resume_text, job)

            # Overall fit
            match_ratio = len(matching) / max(len(job_skills), 1)
            if match_ratio >= 0.8:
                overall = "excellent"
            elif match_ratio >= 0.6:
                overall = "good"
            elif match_ratio >= 0.4:
                overall = "fair"
            else:
                overall = "poor"

            # Recommendations
            recommendations = self._generate_recommendations(
                matching, missing_gaps, exp_match, overall
            )

            return CompareResumeGapResult(
                matching_skills=sorted(list(matching)),
                missing_skills=missing_gaps,
                experience_match=exp_match,
                overall_fit=overall,
                recommendations=recommendations,
            )

        except Exception as e:
            return CompareResumeGapResult(
                matching_skills=[],
                missing_skills=[SkillGap(
                    skill="Error",
                    importance="critical",
                    suggestion=f"Failed to compare: {str(e)}"
                )],
                experience_match="error",
                overall_fit="poor",
                recommendations=["Try again with a different job or check resume format"],
            )

    async def save_application_status(self, args: SaveApplicationArgs) -> SaveApplicationResult:
        """Save or update application status."""
        try:
            # Validate status
            try:
                app_status = ApplicationStatus(args.status.lower())
            except ValueError:
                return SaveApplicationResult(
                    success=False,
                    message=f"Invalid status: {args.status}. Must be one of: saved, applied, interviewing, offer, rejected, withdrawn",
                )

            # Verify job exists
            stmt = select(Job).where(Job.id == args.job_id)
            result = await self.session.execute(stmt)
            job = result.scalar_one_or_none()

            if not job:
                return SaveApplicationResult(
                    success=False,
                    message=f"Job not found: {args.job_id}",
                )

            # Check for existing application
            stmt = select(Application).where(
                and_(Application.job_id == args.job_id, Application.user_id == self.user_id)
            )
            result = await self.session.execute(stmt)
            existing = result.scalar_one_or_none()

            if existing:
                # Update existing
                existing.status = app_status
                existing.notes = args.notes
                existing.updated_at = datetime.now(timezone.utc)
                if app_status == ApplicationStatus.APPLIED and not existing.applied_at:
                    existing.applied_at = datetime.now(timezone.utc)
                await self.session.commit()
                return SaveApplicationResult(
                    success=True,
                    application_id=existing.id,
                    message=f"Updated application status to {args.status}",
                )
            else:
                # Create new
                application = Application(
                    job_id=args.job_id,
                    user_id=self.user_id or uuid.uuid4(),
                    status=app_status,
                    notes=args.notes,
                    applied_at=datetime.now(timezone.utc) if app_status == ApplicationStatus.APPLIED else None,
                )
                self.session.add(application)
                await self.session.commit()
                await self.session.refresh(application)
                return SaveApplicationResult(
                    success=True,
                    application_id=application.id,
                    message=f"Saved application with status {args.status}",
                )

        except Exception as e:
            await self.session.rollback()
            return SaveApplicationResult(
                success=False,
                message=f"Failed to save application: {str(e)}",
            )

    def _extract_skills_from_text(self, text: str) -> set:
        """Extract technical skills from resume text."""
        text_lower = text.lower()

        skill_patterns = {
            "python", "java", "javascript", "typescript", "go", "golang", "rust",
            "c++", "c#", "ruby", "php", "swift", "kotlin", "scala", "r",
            "react", "vue", "angular", "svelte", "next.js", "nextjs", "node.js", "nodejs",
            "express", "django", "flask", "fastapi", "spring", "rails", "laravel",
            "pytorch", "tensorflow", "jax", "keras", "scikit-learn", "sklearn",
            "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly",
            "sql", "postgresql", "mysql", "mongodb", "redis", "elasticsearch",
            "cassandra", "dynamodb", "snowflake", "bigquery", "redshift",
            "aws", "gcp", "azure", "kubernetes", "k8s", "docker", "terraform",
            "ansible", "helm", "prometheus", "grafana", "datadog",
            "git", "linux", "bash", "ci/cd", "jenkins", "github actions", "gitlab ci",
            "spark", "kafka", "airflow", "dbt", "fivetran", "airbyte",
            "huggingface", "transformers", "langchain", "llama", "openai",
            "cuda", "openmp", "mpi", "distributed", "parallel",
            "microservices", "grpc", "rest", "graphql", "websocket",
            "testing", "pytest", "jest", "cypress", "selenium",
        }

        found = set()
        for skill in skill_patterns:
            if " " in skill or "." in skill or "+" in skill or "#" in skill:
                if skill in text_lower:
                    found.add(skill)
            else:
                import re
                if re.search(rf"\b{re.escape(skill)}\b", text_lower):
                    found.add(skill)

        return found

    def _get_skill_suggestion(self, skill: str, importance: str) -> str:
        """Generate learning suggestion for a missing skill."""
        suggestions = {
            "python": "Complete Python basics on Codecademy or freeCodeCamp; build 2-3 projects",
            "sql": "Practice on LeetCode SQL problems; learn PostgreSQL basics",
            "git": "Follow GitHub's Git Handbook; practice branching/merging",
            "aws": "Take AWS Cloud Practitioner free tier labs",
            "kubernetes": "Complete Kubernetes Basics on KodeKloud or CNCF free courses",
            "docker": "Docker's official Get Started tutorial",
            "react": "Official React tutorial; build a small SPA",
            "typescript": "TypeScript Handbook + convert a JS project",
            "pytorch": "PyTorch official tutorials; implement a CNN/RNN",
            "tensorflow": "TensorFlow Keras tutorials; build a simple model",
            "postgresql": "PostgreSQL Tutorial (postgresqltutorial.com); practice joins/indexes",
            "mongodb": "MongoDB University free courses",
        }
        return suggestions.get(skill, f"Search for '{skill} tutorial' and build a small project demonstrating it")

    def _assess_experience_match(self, resume_text: str, job: Job) -> str:
        """Assess experience level match."""
        text_lower = resume_text.lower()

        # Look for years of experience
        import re
        years_matches = re.findall(r"(\d+)\+?\s*(?:years?|yrs?)\s*(?:of\s*)?(?:experience|exp)", text_lower)
        if years_matches:
            max_years = max(int(y) for y in years_matches)
            if job.experience_level.value in ("entry", "intern") and max_years <= 1:
                return "Matches"
            elif job.experience_level.value == "junior" and 1 <= max_years <= 3:
                return "Matches"
            elif job.experience_level.value in ("mid", "senior") and max_years >= 3:
                return "Matches"
            elif max_years > 0:
                return "Partial"

        # Check for internships/projects
        if any(kw in text_lower for kw in ["intern", "internship", "co-op", "project", "capstone"]):
            if job.experience_level.value in ("entry", "intern", "junior"):
                return "Matches"
            return "Partial"

        return "Gaps"

    def _generate_recommendations(
        self,
        matching: set,
        missing_gaps: List[SkillGap],
        exp_match: str,
        overall: str,
    ) -> List[str]:
        """Generate actionable recommendations."""
        recs = []

        critical_missing = [g for g in missing_gaps if g.importance == "critical"]
        if critical_missing:
            recs.append(f"Priority: Learn {', '.join(g.skill for g in critical_missing[:3])} — these are critical for this role")

        important_missing = [g for g in missing_gaps if g.importance == "important"]
        if important_missing:
            recs.append(f"Important: Add {', '.join(g.skill for g in important_missing[:3])} to your learning plan")

        if exp_match == "Gaps":
            recs.append("Highlight relevant projects, coursework, or internships to demonstrate experience")
        elif exp_match == "Partial":
            recs.append("Emphasize transferable skills and relevant projects in your resume")

        if overall in ("fair", "poor"):
            recs.append("Consider applying to more entry-level or internship positions to build experience")

        if matching:
            recs.append(f"Strengths to highlight: {', '.join(sorted(matching)[:5])}")

        return recs


# ──────────────────────────────────────────────────────────────────────────────
# Agent State & Conversation Management
# ──────────────────────────────────────────────────────────────────────────────

@dataclass
class AgentState:
    """Maintains agent state across conversation turns."""
    session_id: str
    user_id: Optional[uuid.UUID] = None
    messages: List[Dict[str, Any]] = field(default_factory=list)
    tools_used: List[AgentToolCall] = field(default_factory=list)
    retrieved_jobs: List[JobSearchResult] = field(default_factory=list)
    resume_text: Optional[str] = None


class CareerAgent:
    """Stateful career assistant with tool-calling capabilities."""

    SYSTEM_PROMPT = """You are an expert career assistant helping users find internships and early-career tech jobs.
You have access to tools to search jobs, compare resumes against job requirements, and save application status.

Guidelines:
- Be concise, actionable, and encouraging
- Always use tools when users ask for job searches, resume comparisons, or application tracking
- Explain your reasoning and cite specific jobs/skills
- When comparing resumes, provide specific skill gaps with learning suggestions
- When saving applications, confirm the status and any notes

Available Tools:
1. search_jobs(query, min_stipend, remote_only, skills, limit) - Find matching jobs
2. compare_resume_gap(resume_text, job_id, job_query) - Identify skill gaps vs a job
3. save_application_status(job_id, status, notes) - Track application progress

If a user provides resume text, store it for future comparisons.
If a user mentions a specific job, offer to compare their resume against it."""

    TOOL_SCHEMAS = [
        {
            "type": "function",
            "function": {
                "name": "search_jobs",
                "description": "Search for internships and early-career jobs matching criteria",
                "parameters": SearchJobsArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "compare_resume_gap",
                "description": "Compare resume against a job to identify skill gaps and get recommendations",
                "parameters": CompareResumeGapArgs.model_json_schema(),
            },
        },
        {
            "type": "function",
            "function": {
                "name": "save_application_status",
                "description": "Save or update application status for a job",
                "parameters": SaveApplicationArgs.model_json_schema(),
            },
        },
    ]

    def __init__(self, session: AsyncSession, user_id: Optional[uuid.UUID] = None):
        self.session = session
        self.user_id = user_id
        self.tools = CareerTools(session, user_id)
        self.client = AsyncOpenAI(
            api_key=settings.effective_api_key.get_secret_value(),
            base_url=settings.effective_base_url,
        )
        self.state: Optional[AgentState] = None

    async def initialize_session(self, session_id: str, resume_text: Optional[str] = None) -> AgentState:
        """Initialize or load agent state for a session."""
        # Try to load existing conversation
        stmt = select(Conversation).where(Conversation.session_id == session_id)
        result = await self.session.execute(stmt)
        conv = result.scalar_one_or_none()

        if conv:
            self.state = AgentState(
                session_id=session_id,
                user_id=conv.user_id,
                messages=conv.messages,
                resume_text=conv.context.get("resume_text"),
            )
        else:
            self.state = AgentState(
                session_id=session_id,
                user_id=self.user_id,
                resume_text=resume_text,
            )

        if resume_text:
            self.state.resume_text = resume_text

        return self.state

    async def chat(self, user_message: str) -> AgentChatResponse:
        """Process a user message and return assistant response."""
        if not self.state:
            raise RuntimeError("Agent not initialized. Call initialize_session first.")

        # Add user message to history
        self.state.messages.append({
            "role": "user",
            "content": user_message,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # Build messages for LLM
        messages = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
        ]

        # Add conversation history (last 10 messages)
        for msg in self.state.messages[-10:]:
            messages.append({"role": msg["role"], "content": msg["content"]})

        # Call LLM with tools
        response = await self.client.chat.completions.create(
            model=settings.llm_model,
            messages=messages,
            tools=self.TOOL_SCHEMAS,
            tool_choice="auto",
            temperature=settings.agent_temperature,
            max_tokens=settings.agent_max_tokens,
        )

        message = response.choices[0].message

        # Handle tool calls
        tool_calls_made = []
        if message.tool_calls:
            for tool_call in message.tool_calls:
                tool_result = await self._execute_tool(tool_call)
                tool_calls_made.append(tool_result)

                # Add tool result to messages for next turn
                self.state.messages.append({
                    "role": "tool",
                    "content": json.dumps(tool_result.result) if tool_result.result else tool_result.error,
                    "tool_call_id": tool_call.id,
                    "name": tool_call.function.name,
                })

            # Get final response after tool execution
            messages.append({
                "role": "assistant",
                "content": message.content or "",
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            })

            final_response = await self.client.chat.completions.create(
                model=settings.llm_model,
                messages=messages,
                temperature=settings.agent_temperature,
                max_tokens=settings.agent_max_tokens,
            )
            final_content = final_response.choices[0].message.content or ""
        else:
            final_content = message.content or ""

        # Add assistant response to history
        self.state.messages.append({
            "role": "assistant",
            "content": final_content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

        # Save conversation state
        await self._save_conversation()

        return AgentChatResponse(
            message=final_content,
            session_id=self.state.session_id,
            tools_used=tool_calls_made,
            retrieved_jobs=self.state.retrieved_jobs,
            suggestions=self._generate_suggestions(final_content),
        )

    async def _execute_tool(self, tool_call) -> AgentToolCall:
        """Execute a tool call and return structured result."""
        name = tool_call.function.name
        args_json = tool_call.function.arguments

        try:
            args = json.loads(args_json)
        except json.JSONDecodeError as e:
            return AgentToolCall(
                tool=name,
                args={},
                error=f"Invalid JSON arguments: {e}",
            )

        try:
            if name == "search_jobs":
                tool_args = SearchJobsArgs(**args)
                result = await self.tools.search_jobs(tool_args)
                self.state.retrieved_jobs = result.jobs
                # Use mode='json' to ensure HttpUrl and other types are serialized
                return AgentToolCall(
                    tool=name,
                    args=args,
                    result=result.model_dump(mode='json'),
                )

            elif name == "compare_resume_gap":
                # Use stored resume if not provided
                if "resume_text" not in args and self.state.resume_text:
                    args["resume_text"] = self.state.resume_text

                tool_args = CompareResumeGapArgs(**args)
                result = await self.tools.compare_resume_gap(tool_args)
                return AgentToolCall(
                    tool=name,
                    args=args,
                    result=result.model_dump(),
                )

            elif name == "save_application_status":
                tool_args = SaveApplicationArgs(**args)
                result = await self.tools.save_application_status(tool_args)
                return AgentToolCall(
                    tool=name,
                    args=args,
                    result=result.model_dump(),
                )

            else:
                return AgentToolCall(
                    tool=name,
                    args=args,
                    error=f"Unknown tool: {name}",
                )

        except Exception as e:
            return AgentToolCall(
                tool=name,
                args=args,
                error=f"Tool execution failed: {str(e)}",
            )

    def _generate_suggestions(self, response: str) -> List[str]:
        """Generate follow-up suggestions based on response."""
        suggestions = []
        response_lower = response.lower()

        if "skill gap" in response_lower or "missing" in response_lower:
            suggestions.append("Ask me to compare your resume against a specific job")
            suggestions.append("Search for jobs requiring those skills to practice")

        if "application" in response_lower or "applied" in response_lower:
            suggestions.append("Track your application status")
            suggestions.append("Set a follow-up reminder")

        if "search" in response_lower or "found" in response_lower:
            suggestions.append("Compare your resume against the top matches")
            suggestions.append("Filter by remote-only or minimum stipend")

        if not suggestions:
            suggestions = [
                "Search for AI/ML internships",
                "Compare your resume to a job",
                "Track an application",
            ]

        return suggestions[:3]

    async def _save_conversation(self):
        """Persist conversation state to database."""
        if not self.state:
            return

        # Upsert conversation
        stmt = select(Conversation).where(Conversation.session_id == self.state.session_id)
        result = await self.session.execute(stmt)
        conv = result.scalar_one_or_none()

        context = {
            "resume_text": self.state.resume_text,
            "retrieved_job_ids": [str(j.id) for j in self.state.retrieved_jobs],
        }

        if conv:
            conv.messages = self.state.messages
            conv.context = context
            conv.updated_at = datetime.now(timezone.utc)
        else:
            conv = Conversation(
                session_id=self.state.session_id,
                user_id=self.state.user_id,
                messages=self.state.messages,
                context=context,
            )
            self.session.add(conv)

        await self.session.commit()