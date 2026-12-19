from exo.types.base import FrozenModel
from exo.types.common import CommandId
from exo.types.text_generation import TextGenerationTaskParams


class TextGeneration(FrozenModel):
    """One request, as every rank of the model runs it. command_id names it: it is the id of
    the API's response, and what /v1/cancel takes."""

    command_id: CommandId
    task_params: TextGenerationTaskParams
