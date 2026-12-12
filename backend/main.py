"""FastAPI application for Personalized Learning OS."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from backend.auth import (
    create_access_token,
    get_current_user,
    hash_password,
    require_teacher,
    verify_password,
)
from backend.config import FRONTEND_DIR
from backend.database import Base, SessionLocal, engine, get_db
from backend.engine import (
    MASTERY_LABELS,
    build_learning_path,
    build_outcome_gap_items,
    classify_mastery,
    get_approved_resources_for_gap,
)
from backend.models import (
    Assessment,
    LearningOutcome,
    MappingReview,
    Progress,
    Question,
    Resource,
    ResourceCompletion,
    StudentResponse,
    Subject,
    Topic,
    User,
)
from backend.schemas import (
    AssessmentHistoryItemOut,
    AssessmentResultOut,
    AssessmentSubmitRequest,
    AuthResponse,
    DashboardOut,
    LearningPathOut,
    LoginRequest,
    OutcomeGapItemOut,
    OutcomeSummaryOut,
    QuestionFeedbackOut,
    QuestionMappingReviewRequest,
    QuizQuestionOut,
    QuizStartResponse,
    RegisterRequest,
    ResourceCompletionRequest,
    ResourceRecommendationOut,
    ResourceReviewUpdateRequest,
    SubjectOut,
    TeacherOutcomeDifficultyOut,
    TeacherOverviewOut,
    TeacherQuestionReviewOut,
    TeacherResourceOut,
    TopicOut,
    UserOut,
)
from backend.seed import seed_database


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initialize database schema and seed initial Foundational Algebra curriculum."""
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        seed_database(db)
    yield


app = FastAPI(
    title="Personalized Learning OS",
    description="Adaptive diagnostic assessment, knowledge-gap detection, and teacher-reviewed learning path API.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def _to_user_out(user: User) -> UserOut:
    return UserOut(id=user.id, name=user.name, email=user.email, role=user.role)


def _resolve_subject(db: Session, subject_id: int | None) -> Subject:
    if subject_id is not None:
        subject = db.get(Subject, subject_id)
    else:
        subject = db.scalar(select(Subject).order_by(Subject.id))
    if not subject:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Subject not found")
    return subject


# ---------------------------------------------------------------------------
# Health & Auth
# ---------------------------------------------------------------------------


@app.get("/api/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "personalized-learning-os"}


@app.post("/api/auth/register", response_model=AuthResponse, status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> AuthResponse:
    email_norm = payload.email.strip().lower()
    existing = db.scalar(select(User).where(User.email == email_norm))
    if existing:
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="An account with this email already exists")

    user = User(
        name=payload.name.strip(),
        email=email_norm,
        role=payload.role,
        password_hash=hash_password(payload.password),
    )
    db.add(user)
    db.commit()
    db.refresh(user)
    token = create_access_token(user)
    return AuthResponse(access_token=token, user=_to_user_out(user))


@app.post("/api/auth/login", response_model=AuthResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> AuthResponse:
    email_norm = payload.email.strip().lower()
    user = db.scalar(select(User).where(User.email == email_norm))
    if not user or not verify_password(payload.password, user.password_hash):
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid email or password")
    token = create_access_token(user)
    return AuthResponse(access_token=token, user=_to_user_out(user))


@app.get("/api/auth/me", response_model=UserOut)
def get_me(current_user: User = Depends(get_current_user)) -> UserOut:
    return _to_user_out(current_user)


# ---------------------------------------------------------------------------
# Curriculum
# ---------------------------------------------------------------------------


@app.get("/api/subjects", response_model=list[SubjectOut])
def list_subjects(db: Session = Depends(get_db)) -> list[SubjectOut]:
    subjects = db.scalars(
        select(Subject)
        .options(selectinload(Subject.topics).selectinload(Topic.outcomes))
        .order_by(Subject.id)
    ).all()
    result: list[SubjectOut] = []
    for subj in subjects:
        topics_out = []
        for topic in sorted(subj.topics, key=lambda t: (t.sequence_order, t.id)):
            outcomes_out = [
                OutcomeSummaryOut(
                    id=o.id,
                    topic_id=o.topic_id,
                    code=o.code,
                    title=o.title,
                    description=o.description,
                    prerequisite_outcome_id=o.prerequisite_outcome_id,
                    sequence_order=o.sequence_order,
                )
                for o in sorted(topic.outcomes, key=lambda o: (o.sequence_order, o.id))
            ]
            topics_out.append(
                TopicOut(
                    id=topic.id,
                    subject_id=topic.subject_id,
                    name=topic.name,
                    description=topic.description,
                    sequence_order=topic.sequence_order,
                    is_foundational=topic.is_foundational,
                    outcomes=outcomes_out,
                )
            )
        result.append(SubjectOut(id=subj.id, name=subj.name, description=subj.description, topics=topics_out))
    return result


# ---------------------------------------------------------------------------
# Student Assessments (FR-01 .. FR-06, FR-09)
# ---------------------------------------------------------------------------


@app.get("/api/assessments/quiz", response_model=QuizStartResponse)
def get_quiz_questions(
    subject_id: int | None = Query(default=None),
    topic_id: int | None = Query(default=None),
    assessment_type: str = Query(default="diagnostic", pattern="^(diagnostic|follow_up)$"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> QuizStartResponse:
    subject = _resolve_subject(db, subject_id)

    topic_stmt = select(Topic).where(Topic.subject_id == subject.id)
    if topic_id is not None:
        topic_stmt = topic_stmt.where(Topic.id == topic_id)
    topics = db.scalars(topic_stmt.order_by(Topic.sequence_order, Topic.id)).all()
    if not topics:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Topic not found in subject")

    topic_map = {t.id: t for t in topics}
    outcomes = db.scalars(
        select(LearningOutcome)
        .where(LearningOutcome.topic_id.in_(topic_map.keys()))
        .order_by(LearningOutcome.sequence_order, LearningOutcome.id)
    ).all()
    outcome_map = {o.id: o for o in outcomes}
    target_outcome_ids = list(outcome_map.keys())

    # For follow-up assessments, focus on the student's current gap outcomes when available
    if assessment_type == "follow_up":
        gap_ids = db.scalars(
            select(Progress.outcome_id).where(
                Progress.student_id == current_user.id,
                Progress.outcome_id.in_(target_outcome_ids),
                Progress.mastery_status.in_(["needs_improvement", "not_understood"]),
            )
        ).all()
        if gap_ids:
            target_outcome_ids = list(gap_ids)

    is_fu_flag = assessment_type == "follow_up"
    questions = db.scalars(
        select(Question)
        .where(Question.outcome_id.in_(target_outcome_ids), Question.is_follow_up == is_fu_flag)
        .order_by(Question.outcome_id, Question.id)
    ).all()

    # Fallback if a custom reassigned outcome lacks follow-up items
    if not questions and assessment_type == "follow_up":
        questions = db.scalars(
            select(Question)
            .where(Question.outcome_id.in_(target_outcome_ids))
            .order_by(Question.outcome_id, Question.id)
        ).all()

    # Order questions by topic sequence -> outcome sequence -> question id
    ordered_questions = sorted(
        questions,
        key=lambda q: (
            topic_map[outcome_map[q.outcome_id].topic_id].sequence_order,
            outcome_map[q.outcome_id].sequence_order,
            q.id,
        ),
    )

    quiz_questions = []
    for q in ordered_questions:
        opts = json.loads(q.options_json)
        random.shuffle(opts)
        quiz_questions.append(
            QuizQuestionOut(
                id=q.id,
                outcome_id=q.outcome_id,
                outcome_code=outcome_map[q.outcome_id].code,
                outcome_title=outcome_map[q.outcome_id].title,
                topic_id=outcome_map[q.outcome_id].topic_id,
                topic_name=topic_map[outcome_map[q.outcome_id].topic_id].name,
                question_text=q.question_text,
                options=opts,
                difficulty=q.difficulty,
                is_follow_up=q.is_follow_up,
            )
        )

    return QuizStartResponse(
        subject_id=subject.id,
        subject_name=subject.name,
        topic_id=topic_id,
        assessment_type=assessment_type,
        questions=quiz_questions,
    )


@app.post("/api/assessments/submit", response_model=AssessmentResultOut, status_code=status.HTTP_201_CREATED)
def submit_assessment(
    payload: AssessmentSubmitRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentResultOut:
    subject = _resolve_subject(db, payload.subject_id)
    question_ids = [ans.question_id for ans in payload.answers]
    questions = db.scalars(
        select(Question).where(Question.id.in_(question_ids))
    ).all()
    question_map = {q.id: q for q in questions}

    if len(question_map) != len(set(question_ids)):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="One or more question IDs are invalid")

    outcomes = db.scalars(
        select(LearningOutcome)
        .join(Topic, LearningOutcome.topic_id == Topic.id)
        .where(Topic.subject_id == subject.id)
        .order_by(Topic.sequence_order, LearningOutcome.sequence_order)
    ).all()
    outcome_map = {o.id: o for o in outcomes}
    topics = db.scalars(select(Topic).where(Topic.subject_id == subject.id)).all()
    topic_map = {t.id: t for t in topics}

    assessment = Assessment(
        student_id=current_user.id,
        subject_id=subject.id,
        topic_id=payload.topic_id,
        assessment_type=payload.assessment_type,
        score_percent=0.0,
        total_questions=len(payload.answers),
        correct_count=0,
    )
    db.add(assessment)
    db.flush()

    total_correct = 0
    counts_by_outcome: dict[int, list[int]] = defaultdict(lambda: [0, 0])  # [correct, total]
    feedback_list: list[QuestionFeedbackOut] = []

    for ans in payload.answers:
        q = question_map[ans.question_id]
        if q.outcome_id not in outcome_map:
            raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Question does not belong to selected subject")
        is_correct = ans.selected_option.strip() == q.correct_option.strip()
        if is_correct:
            total_correct += 1
            counts_by_outcome[q.outcome_id][0] += 1
        counts_by_outcome[q.outcome_id][1] += 1

        db.add(
            StudentResponse(
                assessment_id=assessment.id,
                question_id=q.id,
                selected_option=ans.selected_option,
                is_correct=is_correct,
            )
        )
        outcome = outcome_map[q.outcome_id]
        feedback_list.append(
            QuestionFeedbackOut(
                question_id=q.id,
                question_text=q.question_text,
                outcome_id=outcome.id,
                outcome_code=outcome.code,
                outcome_title=outcome.title,
                selected_option=ans.selected_option,
                correct_option=q.correct_option,
                is_correct=is_correct,
                explanation=q.explanation,
            )
        )

    score_percent = round((total_correct / len(payload.answers)) * 100.0, 1)
    assessment.correct_count = total_correct
    assessment.score_percent = score_percent

    # Update concept-level Progress for each assessed learning outcome
    for oid, (c_count, t_count) in counts_by_outcome.items():
        accuracy = round((c_count / t_count) * 100.0, 1) if t_count > 0 else 0.0
        mastery = classify_mastery(accuracy)
        prog = db.scalar(
            select(Progress).where(Progress.student_id == current_user.id, Progress.outcome_id == oid)
        )
        if prog:
            prog.mastery_status = mastery
            prog.accuracy_percent = accuracy
            prog.attempts_count += 1
        else:
            db.add(
                Progress(
                    student_id=current_user.id,
                    outcome_id=oid,
                    mastery_status=mastery,
                    accuracy_percent=accuracy,
                    attempts_count=1,
                )
            )

    db.commit()
    db.refresh(assessment)

    counts_tuples = {oid: (vals[0], vals[1]) for oid, vals in counts_by_outcome.items()}
    gap_report = build_outcome_gap_items(outcomes, topic_map, counts_tuples)

    recommendations: list[ResourceRecommendationOut] = []
    for item in gap_report:
        if item.mastery_status in ("needs_improvement", "not_understood"):
            missed = item.total_count - item.correct_count
            recs = get_approved_resources_for_gap(
                db=db,
                student_id=current_user.id,
                outcome=outcome_map[item.outcome_id],
                mastery_status=item.mastery_status,
                accuracy_percent=item.accuracy_percent,
                missed_count=missed,
                total_count=item.total_count,
            )
            recommendations.extend(recs)

    return AssessmentResultOut(
        assessment_id=assessment.id,
        assessment_type=assessment.assessment_type,
        subject_id=assessment.subject_id,
        topic_id=assessment.topic_id,
        score_percent=assessment.score_percent,
        correct_count=assessment.correct_count,
        total_questions=assessment.total_questions,
        created_at=assessment.created_at,
        question_feedback=feedback_list,
        gap_report=gap_report,
        recommendations=recommendations,
    )


@app.get("/api/assessments/history", response_model=list[AssessmentHistoryItemOut])
def get_assessment_history(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[AssessmentHistoryItemOut]:
    assessments = db.scalars(
        select(Assessment)
        .where(Assessment.student_id == current_user.id)
        .order_by(Assessment.created_at.desc(), Assessment.id.desc())
    ).all()
    topics = {t.id: t.name for t in db.scalars(select(Topic)).all()}
    return [
        AssessmentHistoryItemOut(
            id=a.id,
            assessment_type=a.assessment_type,
            topic_id=a.topic_id,
            topic_name=topics.get(a.topic_id) if a.topic_id else "Full Subject",
            score_percent=a.score_percent,
            correct_count=a.correct_count,
            total_questions=a.total_questions,
            created_at=a.created_at,
        )
        for a in assessments
    ]


@app.get("/api/assessments/{assessment_id}", response_model=AssessmentResultOut)
def get_assessment_detail(
    assessment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AssessmentResultOut:
    assessment = db.get(Assessment, assessment_id)
    if not assessment or (assessment.student_id != current_user.id and current_user.role != "teacher"):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Assessment not found")

    responses = db.scalars(
        select(StudentResponse)
        .options(selectinload(StudentResponse.question))
        .where(StudentResponse.assessment_id == assessment.id)
        .order_by(StudentResponse.id)
    ).all()

    outcomes = db.scalars(
        select(LearningOutcome)
        .join(Topic, LearningOutcome.topic_id == Topic.id)
        .where(Topic.subject_id == assessment.subject_id)
        .order_by(Topic.sequence_order, LearningOutcome.sequence_order)
    ).all()
    outcome_map = {o.id: o for o in outcomes}
    topics = {t.id: t for t in db.scalars(select(Topic).where(Topic.subject_id == assessment.subject_id)).all()}

    counts_by_outcome: dict[int, list[int]] = defaultdict(lambda: [0, 0])
    feedback_list: list[QuestionFeedbackOut] = []
    for resp in responses:
        q = resp.question
        outcome = outcome_map[q.outcome_id]
        counts_by_outcome[outcome.id][1] += 1
        if resp.is_correct:
            counts_by_outcome[outcome.id][0] += 1
        feedback_list.append(
            QuestionFeedbackOut(
                question_id=q.id,
                question_text=q.question_text,
                outcome_id=outcome.id,
                outcome_code=outcome.code,
                outcome_title=outcome.title,
                selected_option=resp.selected_option,
                correct_option=q.correct_option,
                is_correct=resp.is_correct,
                explanation=q.explanation,
            )
        )

    counts_tuples = {oid: (vals[0], vals[1]) for oid, vals in counts_by_outcome.items()}
    gap_report = build_outcome_gap_items(outcomes, topics, counts_tuples)

    recommendations: list[ResourceRecommendationOut] = []
    for item in gap_report:
        if item.mastery_status in ("needs_improvement", "not_understood"):
            missed = item.total_count - item.correct_count
            recommendations.extend(
                get_approved_resources_for_gap(
                    db=db,
                    student_id=assessment.student_id,
                    outcome=outcome_map[item.outcome_id],
                    mastery_status=item.mastery_status,
                    accuracy_percent=item.accuracy_percent,
                    missed_count=missed,
                    total_count=item.total_count,
                )
            )

    return AssessmentResultOut(
        assessment_id=assessment.id,
        assessment_type=assessment.assessment_type,
        subject_id=assessment.subject_id,
        topic_id=assessment.topic_id,
        score_percent=assessment.score_percent,
        correct_count=assessment.correct_count,
        total_questions=assessment.total_questions,
        created_at=assessment.created_at,
        question_feedback=feedback_list,
        gap_report=gap_report,
        recommendations=recommendations,
    )


# ---------------------------------------------------------------------------
# Personalized Learning Path & Resource Completions (PRD 5.3, 5.4)
# ---------------------------------------------------------------------------


@app.get("/api/learning-path", response_model=LearningPathOut)
def get_learning_path(
    subject_id: int | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> LearningPathOut:
    subject = _resolve_subject(db, subject_id)
    has_diag, needs_reassess, gap_ids, steps = build_learning_path(db, current_user.id, subject.id)
    return LearningPathOut(
        subject_name=subject.name,
        has_diagnostic=has_diag,
        needs_reassessment=needs_reassess,
        gap_outcome_ids=gap_ids,
        steps=steps,
    )


@app.post("/api/resources/{resource_id}/complete")
def toggle_resource_completion(
    resource_id: int,
    payload: ResourceCompletionRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> dict[str, bool | int]:
    resource = db.get(Resource, resource_id)
    if not resource:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found")

    existing = db.scalar(
        select(ResourceCompletion).where(
            ResourceCompletion.student_id == current_user.id,
            ResourceCompletion.resource_id == resource_id,
        )
    )
    if payload.completed and not existing:
        db.add(ResourceCompletion(student_id=current_user.id, resource_id=resource_id))
        db.commit()
    elif not payload.completed and existing:
        db.delete(existing)
        db.commit()

    return {"resource_id": resource_id, "completed": payload.completed}


# ---------------------------------------------------------------------------
# Student Progress Dashboard (PRD 5.5, FR-07, FR-10)
# ---------------------------------------------------------------------------


@app.get("/api/dashboard", response_model=DashboardOut)
def get_student_dashboard(
    subject_id: int | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> DashboardOut:
    subject = _resolve_subject(db, subject_id)
    topics = db.scalars(
        select(Topic).where(Topic.subject_id == subject.id).order_by(Topic.sequence_order, Topic.id)
    ).all()
    topic_map = {t.id: t for t in topics}

    outcomes = db.scalars(
        select(LearningOutcome)
        .where(LearningOutcome.topic_id.in_(topic_map.keys()))
        .order_by(LearningOutcome.sequence_order, LearningOutcome.id)
    ).all()
    outcomes_sorted = sorted(outcomes, key=lambda o: (topic_map[o.topic_id].sequence_order, o.sequence_order, o.id))

    progress_rows = db.scalars(select(Progress).where(Progress.student_id == current_user.id)).all()
    prog_map = {p.outcome_id: p for p in progress_rows}

    outcome_progress: list[OutcomeGapItemOut] = []
    revision_highlights: list[OutcomeGapItemOut] = []
    strong_count = 0
    needs_improvement_count = 0
    not_understood_count = 0
    unassessed_count = 0
    accuracy_sum = 0.0

    for o in outcomes_sorted:
        topic = topic_map[o.topic_id]
        p = prog_map.get(o.id)
        if not p:
            unassessed_count += 1
            continue
        accuracy_sum += p.accuracy_percent
        if p.mastery_status == "strong":
            strong_count += 1
        elif p.mastery_status == "needs_improvement":
            needs_improvement_count += 1
        else:
            not_understood_count += 1

        item = OutcomeGapItemOut(
            outcome_id=o.id,
            outcome_code=o.code,
            outcome_title=o.title,
            outcome_description=o.description,
            topic_id=topic.id,
            topic_name=topic.name,
            is_foundational=topic.is_foundational,
            correct_count=p.attempts_count,
            total_count=p.attempts_count,
            accuracy_percent=p.accuracy_percent,
            mastery_status=p.mastery_status,
            mastery_label=MASTERY_LABELS[p.mastery_status],
        )
        outcome_progress.append(item)
        if p.mastery_status in ("needs_improvement", "not_understood"):
            revision_highlights.append(item)

    total_outcomes = len(outcomes_sorted)
    overall_progress = round(accuracy_sum / total_outcomes, 1) if total_outcomes > 0 else 0.0

    completed_resources_count = db.scalar(
        select(func.count(ResourceCompletion.id)).where(ResourceCompletion.student_id == current_user.id)
    ) or 0

    gap_outcome_ids = [item.outcome_id for item in revision_highlights]
    total_recommended = (
        db.scalar(
            select(func.count(Resource.id)).where(
                Resource.outcome_id.in_(gap_outcome_ids),
                Resource.review_status == "approved",
            )
        )
        if gap_outcome_ids
        else 0
    ) or 0

    assessments = db.scalars(
        select(Assessment)
        .where(Assessment.student_id == current_user.id, Assessment.subject_id == subject.id)
        .order_by(Assessment.created_at.asc(), Assessment.id.asc())
    ).all()
    history = [
        AssessmentHistoryItemOut(
            id=a.id,
            assessment_type=a.assessment_type,
            topic_id=a.topic_id,
            topic_name=topic_map[a.topic_id].name if a.topic_id and a.topic_id in topic_map else "Full Subject",
            score_percent=a.score_percent,
            correct_count=a.correct_count,
            total_questions=a.total_questions,
            created_at=a.created_at,
        )
        for a in assessments
    ]

    return DashboardOut(
        student_name=current_user.name,
        subject_name=subject.name,
        overall_progress_percent=overall_progress,
        total_outcomes=total_outcomes,
        strong_count=strong_count,
        needs_improvement_count=needs_improvement_count,
        not_understood_count=not_understood_count,
        unassessed_count=unassessed_count,
        completed_resources_count=int(completed_resources_count),
        total_recommended_resources_count=int(total_recommended),
        outcome_progress=outcome_progress,
        revision_highlights=revision_highlights,
        assessment_history=history,
    )


# ---------------------------------------------------------------------------
# Teacher Review System (PRD 5.6, FR-08, Section 11)
# ---------------------------------------------------------------------------


@app.get("/api/teacher/overview", response_model=TeacherOverviewOut)
def teacher_overview(
    _teacher: User = Depends(require_teacher),
    db: Session = Depends(get_db),
) -> TeacherOverviewOut:
    total_students = db.scalar(select(func.count(User.id)).where(User.role == "student")) or 0
    total_assessments = db.scalar(select(func.count(Assessment.id))) or 0
    approved_resources = db.scalar(select(func.count(Resource.id)).where(Resource.review_status == "approved")) or 0
    pending_resources = db.scalar(select(func.count(Resource.id)).where(Resource.review_status == "pending")) or 0

    latest_flagged = 0
    questions = db.scalars(select(Question).options(selectinload(Question.reviews))).all()
    for q in questions:
        if q.reviews and q.reviews[0].status == "flagged":
            latest_flagged += 1

    outcomes = db.scalars(
        select(LearningOutcome)
        .join(Topic, LearningOutcome.topic_id == Topic.id)
        .order_by(Topic.sequence_order, LearningOutcome.sequence_order)
    ).all()
    topics = {t.id: t.name for t in db.scalars(select(Topic)).all()}
    progress_rows = db.scalars(select(Progress)).all()

    prog_by_outcome: dict[int, list[Progress]] = defaultdict(list)
    for p in progress_rows:
        prog_by_outcome[p.outcome_id].append(p)

    difficulties: list[TeacherOutcomeDifficultyOut] = []
    for o in outcomes:
        rows = prog_by_outcome.get(o.id, [])
        avg_acc = round(sum(r.accuracy_percent for r in rows) / len(rows), 1) if rows else 0.0
        gap_cnt = sum(1 for r in rows if r.mastery_status in ("needs_improvement", "not_understood"))
        difficulties.append(
            TeacherOutcomeDifficultyOut(
                outcome_id=o.id,
                outcome_code=o.code,
                outcome_title=o.title,
                topic_name=topics.get(o.topic_id, ""),
                assessed_students=len(rows),
                average_accuracy_percent=avg_acc,
                gap_students_count=gap_cnt,
            )
        )

    return TeacherOverviewOut(
        total_students=int(total_students),
        total_assessments=int(total_assessments),
        approved_resources=int(approved_resources),
        pending_resources=int(pending_resources),
        flagged_questions=latest_flagged,
        outcome_difficulties=difficulties,
    )


@app.get("/api/teacher/questions", response_model=list[TeacherQuestionReviewOut])
def teacher_list_questions(
    _teacher: User = Depends(require_teacher),
    db: Session = Depends(get_db),
) -> list[TeacherQuestionReviewOut]:
    questions = db.scalars(
        select(Question)
        .options(selectinload(Question.outcome).selectinload(LearningOutcome.topic), selectinload(Question.reviews))
        .order_by(Question.outcome_id, Question.id)
    ).all()
    return [
        TeacherQuestionReviewOut(
            id=q.id,
            question_text=q.question_text,
            options=json.loads(q.options_json),
            correct_option=q.correct_option,
            difficulty=q.difficulty,
            is_follow_up=q.is_follow_up,
            outcome_id=q.outcome_id,
            outcome_code=q.outcome.code,
            outcome_title=q.outcome.title,
            topic_name=q.outcome.topic.name,
            latest_review_status=q.reviews[0].status if q.reviews else None,
            latest_review_feedback=q.reviews[0].feedback if q.reviews else None,
        )
        for q in questions
    ]


@app.post("/api/teacher/questions/{question_id}/review", response_model=TeacherQuestionReviewOut)
def teacher_review_question(
    question_id: int,
    payload: QuestionMappingReviewRequest,
    teacher: User = Depends(require_teacher),
    db: Session = Depends(get_db),
) -> TeacherQuestionReviewOut:
    question = db.scalar(
        select(Question)
        .options(selectinload(Question.outcome).selectinload(LearningOutcome.topic), selectinload(Question.reviews))
        .where(Question.id == question_id)
    )
    if not question:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Question not found")

    if payload.reassign_outcome_id is not None:
        target_outcome = db.get(LearningOutcome, payload.reassign_outcome_id)
        if not target_outcome:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Target learning outcome not found")
        question.outcome_id = target_outcome.id

    review = MappingReview(
        question_id=question.id,
        teacher_id=teacher.id,
        status=payload.status,
        feedback=payload.feedback.strip(),
        suggested_outcome_id=payload.reassign_outcome_id,
    )
    db.add(review)
    db.commit()

    db.refresh(question)
    outcome = db.scalar(
        select(LearningOutcome).options(selectinload(LearningOutcome.topic)).where(LearningOutcome.id == question.outcome_id)
    )
    return TeacherQuestionReviewOut(
        id=question.id,
        question_text=question.question_text,
        options=json.loads(question.options_json),
        correct_option=question.correct_option,
        difficulty=question.difficulty,
        is_follow_up=question.is_follow_up,
        outcome_id=question.outcome_id,
        outcome_code=outcome.code,
        outcome_title=outcome.title,
        topic_name=outcome.topic.name,
        latest_review_status=review.status,
        latest_review_feedback=review.feedback,
    )


@app.get("/api/teacher/resources", response_model=list[TeacherResourceOut])
def teacher_list_resources(
    review_status: str | None = Query(default=None),
    _teacher: User = Depends(require_teacher),
    db: Session = Depends(get_db),
) -> list[TeacherResourceOut]:
    stmt = select(Resource).options(selectinload(Resource.outcome)).order_by(Resource.review_status.desc(), Resource.id)
    if review_status:
        stmt = stmt.where(Resource.review_status == review_status)
    resources = db.scalars(stmt).all()
    return [
        TeacherResourceOut(
            id=r.id,
            outcome_id=r.outcome_id,
            outcome_code=r.outcome.code,
            outcome_title=r.outcome.title,
            title=r.title,
            resource_type=r.resource_type,
            resource_link=r.resource_link,
            source=r.source,
            difficulty_level=r.difficulty_level,
            estimated_minutes=r.estimated_minutes,
            summary=r.summary,
            review_status=r.review_status,
            teacher_feedback=r.teacher_feedback,
        )
        for r in resources
    ]


@app.patch("/api/teacher/resources/{resource_id}/review", response_model=TeacherResourceOut)
def teacher_review_resource(
    resource_id: int,
    payload: ResourceReviewUpdateRequest,
    _teacher: User = Depends(require_teacher),
    db: Session = Depends(get_db),
) -> TeacherResourceOut:
    resource = db.scalar(select(Resource).options(selectinload(Resource.outcome)).where(Resource.id == resource_id))
    if not resource:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found")

    resource.review_status = payload.review_status
    resource.teacher_feedback = payload.teacher_feedback.strip()
    db.commit()
    db.refresh(resource)

    return TeacherResourceOut(
        id=resource.id,
        outcome_id=resource.outcome_id,
        outcome_code=resource.outcome.code,
        outcome_title=resource.outcome.title,
        title=resource.title,
        resource_type=resource.resource_type,
        resource_link=resource.resource_link,
        source=resource.source,
        difficulty_level=resource.difficulty_level,
        estimated_minutes=resource.estimated_minutes,
        summary=resource.summary,
        review_status=resource.review_status,
        teacher_feedback=resource.teacher_feedback,
    )


# ---------------------------------------------------------------------------
# Static Frontend Serving
# ---------------------------------------------------------------------------

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


@app.get("/", include_in_schema=False)
def serve_frontend():
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Frontend not built")
    return FileResponse(index_file)
import os
from fastapi.staticfiles import StaticFiles

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="static")

@app.get("/{full_path:path}", include_in_schema=False)
async def serve_frontend(full_path: str):
    index_file = FRONTEND_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Frontend index.html not found")
    return FileResponse(index_file)