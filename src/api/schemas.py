"""Pydantic v2 request, response, and error validation schemas for the FastAPI service."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, model_validator


class HouseFeaturesInput(BaseModel):
    """Input features representing a house from the Kaggle House Prices schema.

    Core predictors (`OverallQual`, `GrLivArea`, `YearBuilt`) are required;
    optional columns default to typical residential values, and extra Kaggle
    columns (all 79 features) are accepted seamlessly via `extra='allow'`.
    """

    model_config = ConfigDict(
        populate_by_name=True,
        extra="allow",
        json_schema_extra={
            "example": {
                "OverallQual": 7,
                "OverallCond": 5,
                "GrLivArea": 1710,
                "YearBuilt": 2003,
                "YearRemodAdd": 2003,
                "TotalBsmtSF": 856,
                "1stFlrSF": 856,
                "2ndFlrSF": 854,
                "FullBath": 2,
                "HalfBath": 1,
                "BedroomAbvGr": 3,
                "TotRmsAbvGrd": 8,
                "GarageCars": 2,
                "GarageArea": 548,
                "LotArea": 8450,
                "Neighborhood": "CollgCr",
                "MSZoning": "RL",
                "KitchenQual": "Gd",
                "ExterQual": "Gd",
                "CentralAir": "Y",
                "Fireplaces": 0,
                "YrSold": 2008,
            }
        },
    )

    # Required core predictors
    OverallQual: int = Field(
        ...,
        ge=1,
        le=10,
        description="Overall material and finish quality rating (1-10).",
    )
    GrLivArea: float = Field(
        ...,
        gt=0,
        le=20000,
        description="Above-grade (ground) living area in square feet.",
    )
    YearBuilt: int = Field(
        ...,
        ge=1800,
        le=2030,
        description="Original construction year.",
    )

    # Key optional Kaggle features
    MSSubClass: Optional[int] = Field(default=60, ge=20, le=190)
    MSZoning: Optional[str] = Field(default="RL")
    LotFrontage: Optional[float] = Field(default=None, ge=0, le=500)
    LotArea: Optional[float] = Field(default=8500.0, gt=0, le=500000)
    Neighborhood: Optional[str] = Field(default="NAmes")
    BldgType: Optional[str] = Field(default="1Fam")
    HouseStyle: Optional[str] = Field(default="2Story")
    OverallCond: Optional[int] = Field(default=5, ge=1, le=10)
    YearRemodAdd: Optional[int] = Field(default=None, ge=1800, le=2030)
    ExterQual: Optional[str] = Field(default="TA")
    Foundation: Optional[str] = Field(default="PConc")
    BsmtQual: Optional[str] = Field(default="Gd")
    TotalBsmtSF: Optional[float] = Field(default=0.0, ge=0, le=20000)
    CentralAir: Optional[Literal["Y", "N"]] = Field(default="Y")
    FirstFlrSF: Optional[float] = Field(
        default=None, alias="1stFlrSF", ge=0, le=20000
    )
    SecondFlrSF: Optional[float] = Field(
        default=0.0, alias="2ndFlrSF", ge=0, le=20000
    )
    BsmtFullBath: Optional[int] = Field(default=0, ge=0, le=10)
    BsmtHalfBath: Optional[int] = Field(default=0, ge=0, le=10)
    FullBath: Optional[int] = Field(default=2, ge=0, le=10)
    HalfBath: Optional[int] = Field(default=0, ge=0, le=10)
    BedroomAbvGr: Optional[int] = Field(default=3, ge=0, le=20)
    KitchenQual: Optional[str] = Field(default="TA")
    TotRmsAbvGrd: Optional[int] = Field(default=6, ge=1, le=30)
    Fireplaces: Optional[int] = Field(default=0, ge=0, le=10)
    GarageType: Optional[str] = Field(default="Attchd")
    GarageYrBlt: Optional[float] = Field(default=None, ge=1800, le=2030)
    GarageFinish: Optional[str] = Field(default="RFn")
    GarageCars: Optional[int] = Field(default=2, ge=0, le=10)
    GarageArea: Optional[float] = Field(default=450.0, ge=0, le=5000)
    WoodDeckSF: Optional[float] = Field(default=0.0, ge=0, le=5000)
    OpenPorchSF: Optional[float] = Field(default=0.0, ge=0, le=5000)
    EnclosedPorch: Optional[float] = Field(default=0.0, ge=0, le=5000)
    ThreeSsnPorch: Optional[float] = Field(
        default=0.0, alias="3SsnPorch", ge=0, le=5000
    )
    ScreenPorch: Optional[float] = Field(default=0.0, ge=0, le=5000)
    PoolArea: Optional[float] = Field(default=0.0, ge=0, le=5000)
    MoSold: Optional[int] = Field(default=6, ge=1, le=12)
    YrSold: Optional[int] = Field(default=2010, ge=1900, le=2035)
    SaleCondition: Optional[str] = Field(default="Normal")

    @model_validator(mode="after")
    def validate_consistency(self) -> "HouseFeaturesInput":
        if self.YearRemodAdd is None:
            self.YearRemodAdd = self.YearBuilt
        if self.YearRemodAdd < self.YearBuilt:
            raise ValueError(
                f"YearRemodAdd ({self.YearRemodAdd}) cannot be earlier than YearBuilt ({self.YearBuilt})."
            )
        if self.YrSold is not None and self.YrSold < self.YearBuilt:
            raise ValueError(
                f"YrSold ({self.YrSold}) cannot be earlier than YearBuilt ({self.YearBuilt})."
            )
        if self.FirstFlrSF is None:
            second_flr = self.SecondFlrSF or 0.0
            self.FirstFlrSF = max(0.0, float(self.GrLivArea) - float(second_flr))
        return self

    def to_feature_dict(self) -> Dict[str, Any]:
        """Convert validated input into a dictionary using exact Kaggle column names."""
        return self.model_dump(by_alias=True)


class BatchPredictionRequest(BaseModel):
    """Batch prediction payload containing one or more house feature records."""

    items: List[HouseFeaturesInput] = Field(
        ...,
        min_length=1,
        description="Non-empty list of house feature objects to predict.",
    )


class PredictionResponse(BaseModel):
    """Structured response for a single house price prediction."""

    request_id: str
    predicted_price: float = Field(..., description="Predicted SalePrice in USD.")
    currency: str = "USD"
    model_name: str
    model_version: str
    mlflow_run_id: Optional[str] = None
    latency_ms: float
    timestamp: str


class BatchSummary(BaseModel):
    """Aggregate distribution metrics across a batch of predictions."""

    min_price: float
    max_price: float
    mean_price: float


class BatchPredictionResponse(BaseModel):
    """Structured response for batch house price predictions."""

    request_id: str
    count: int
    predictions: List[float]
    summary: BatchSummary
    currency: str = "USD"
    model_name: str
    model_version: str
    mlflow_run_id: Optional[str] = None
    latency_ms: float
    timestamp: str


class HealthResponse(BaseModel):
    """Service liveness and readiness status payload."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    uptime_sec: float
    system_metrics: Dict[str, Any]
    timestamp: str


class ModelInfoResponse(BaseModel):
    """Detailed active model metadata and training evaluation metrics."""

    model_loaded: bool
    model_source: str
    model_name: Optional[str] = None
    model_version: Optional[str] = None
    mlflow_run_id: Optional[str] = None
    mlflow_experiment_name: Optional[str] = None
    trained_at: Optional[str] = None
    metrics: Dict[str, Any] = Field(default_factory=dict)
    feature_count: int = 0
    top_features: List[Dict[str, Any]] = Field(default_factory=list)


class ErrorDetail(BaseModel):
    """Individual validation or domain error entry."""

    field: Optional[str] = None
    message: str
    type: Optional[str] = None


class ErrorResponse(BaseModel):
    """Consistent structured error envelope returned for 4xx/5xx responses."""

    error: str
    message: str
    status_code: int
    request_id: Optional[str] = None
    details: List[ErrorDetail] = Field(default_factory=list)
    timestamp: str
