from pydantic import BaseModel, ConfigDict, Field, create_model

Transaction = create_model(
    'Transaction',
    __config__=ConfigDict(extra='forbid', allow_inf_nan=False),
    Time=(float, Field(ge=0)),
    Amount=(float, Field(ge=0)),
    **{f'V{i}': (float, Field()) for i in range(1, 29)},
)


class Prediction(BaseModel):
    fraud_probability: float
    prediction: int
    threshold: float
    model_version: str
