from pathlib import Path

from fastapi import APIRouter, Depends, File, UploadFile
from fastapi.responses import FileResponse, Response
from starlette.concurrency import run_in_threadpool

from app.core.errors import AppError
from app.core.model_resources import run_model_work
from app.api.dependencies import AuthenticatedContext, get_authenticated_context
from app.models.dataset_intelligence import DatasetIntelligenceResponse
from app.models.model_generator import TrainModelRequest, TrainModelResponse
from app.services import dataset_intelligence, tabular_models

router = APIRouter()
SAMPLE_CSV_PATH = Path(__file__).parents[3] / "samples" / "tabular_sample.csv"


async def _read_csv(file: UploadFile) -> tuple[bytes, str]:
    try:
        filename = file.filename or ""
        if not filename.lower().endswith(".csv"):
            raise AppError(422, "CSV_REQUIRED", "Upload a file with a .csv extension.")
        if file.size is not None and file.size > tabular_models.MAX_FILE_BYTES:
            raise AppError(413, "CSV_TOO_LARGE", "CSV exceeds the 10 MB upload limit.")
        content = await file.read(tabular_models.MAX_FILE_BYTES + 1)
        if len(content) > tabular_models.MAX_FILE_BYTES:
            raise AppError(413, "CSV_TOO_LARGE", "CSV exceeds the 10 MB upload limit.")
        return content, filename
    finally:
        await file.close()


def _input_error(exc: tabular_models.ModelInputError) -> AppError:
    if isinstance(exc, tabular_models.CacheCapacityError):
        return AppError(429, "MODEL_CACHE_LIMIT", str(exc))
    if isinstance(exc, tabular_models.TrainingLimitError):
        return AppError(429, "TRAINING_LIMIT_REACHED", str(exc))
    if isinstance(exc, tabular_models.CandidateEvaluationError):
        return AppError(
            422,
            "SELECTED_CANDIDATE_EVALUATION_FAILED",
            str(exc),
            details={
                "selected_model_name": exc.selected_model_name,
                "selection_metric": exc.selection_metric,
                "selection_value": exc.selection_value,
                "candidate_failures": exc.candidate_failures,
            },
        )
    if isinstance(exc, tabular_models.CandidateTrainingError):
        return AppError(
            422,
            "CANDIDATE_TRAINING_FAILED",
            str(exc),
            details={"candidate_failures": exc.candidate_failures},
        )
    message = str(exc)
    if "not found" in message.lower() or "cache is full" in message.lower():
        return AppError(404, "MODEL_RESOURCE_UNAVAILABLE", "The dataset or model was not found or is no longer available.")
    if "10 mb" in message.lower() or "50,000-row" in message.lower() or "100-column" in message.lower():
        return AppError(413, "CSV_LIMIT_EXCEEDED", message)
    return AppError(422, "INVALID_MODEL_INPUT", message)


@router.post("/datasets/preview")
async def preview_dataset(file: UploadFile = File(...), context: AuthenticatedContext = Depends(get_authenticated_context)) -> dict:
    content, filename = await _read_csv(file)
    try:
        return await run_in_threadpool(run_model_work, str(context.user_id), tabular_models.preview_dataset, content, filename, str(context.user_id))
    except tabular_models.ModelInputError as exc:
        raise _input_error(exc) from exc
    finally:
        await file.close()


@router.post("/datasets/{dataset_id}/intelligence", response_model=DatasetIntelligenceResponse)
def analyze_dataset(dataset_id: str, context: AuthenticatedContext = Depends(get_authenticated_context)) -> dict:
    try:
        return run_model_work(str(context.user_id), dataset_intelligence.analyze_dataset, dataset_id, str(context.user_id))
    except tabular_models.ModelInputError as exc:
        raise _input_error(exc) from exc


@router.get("/sample")
def download_sample_csv(context: AuthenticatedContext = Depends(get_authenticated_context)) -> FileResponse:
    return FileResponse(SAMPLE_CSV_PATH, media_type="text/csv", filename="tabular_sample.csv")


@router.post("/train", response_model=TrainModelResponse)
def train_model(payload: TrainModelRequest, context: AuthenticatedContext = Depends(get_authenticated_context)) -> dict:
    try:
        return run_model_work(str(context.user_id), tabular_models.train_model, payload.dataset_id, payload.target_column, payload.task, str(context.user_id))
    except tabular_models.ModelInputError as exc:
        raise _input_error(exc) from exc


@router.get("/models/{model_id}/download")
def download_model(model_id: str, context: AuthenticatedContext = Depends(get_authenticated_context)) -> Response:
    try:
        model_bytes = run_model_work(str(context.user_id), tabular_models.download_model_bytes, model_id, str(context.user_id))
    except tabular_models.ModelInputError as exc:
        raise _input_error(exc) from exc
    return Response(
        content=model_bytes,
        media_type="application/octet-stream",
        headers={"Content-Disposition": f'attachment; filename="uaf-model-{model_id}.joblib"'},
    )


@router.post("/models/{model_id}/predict")
async def predict_with_model(model_id: str, file: UploadFile = File(...), context: AuthenticatedContext = Depends(get_authenticated_context)) -> dict:
    content, filename = await _read_csv(file)
    try:
        return await run_in_threadpool(run_model_work, str(context.user_id), tabular_models.predict_csv, model_id, content, filename, str(context.user_id))
    except tabular_models.ModelInputError as exc:
        raise _input_error(exc) from exc
    finally:
        await file.close()
