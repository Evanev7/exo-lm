from exo.shared.types.common import CommandId
from exo.shared.types.text_generation import TextGenerationTaskParams
from exo.utils.pydantic_ext import FrozenModel


class TextGeneration(FrozenModel):
    """One request, as every rank of the model runs it. command_id names it: it is the id of
    the API's response, and what /v1/cancel takes."""

    command_id: CommandId
    task_params: TextGenerationTaskParams
