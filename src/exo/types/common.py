from typing import Any, Self
from uuid import uuid4

from pydantic import GetCoreSchemaHandler
from pydantic_core import CoreSchema, core_schema


class Id(str):
    def __new__(cls, value: str | None = None) -> Self:
        return super().__new__(cls, value or str(uuid4()))

    @classmethod
    def __get_pydantic_core_schema__(
        cls, _source: type, handler: GetCoreSchemaHandler
    ) -> core_schema.CoreSchema:
        # Just use a plain string schema
        # A class is a function of its constructor's argument; zuban does not see Self so
        return core_schema.no_info_after_validator_function(
            cls,  # type: ignore[arg-type]
            core_schema.str_schema(),
        )


class ModelId(Id):
    def normalize(self) -> str:
        """This id as a single file or directory name (e.g. the model's folder).

        Raises ValueError for ids that would name the parent or current directory,
        so a model id can never make a path escape the directory it is joined to.
        """
        name = self.replace("/", "--")
        if name in ("", ".", ".."):
            raise ValueError(f"{str(self)!r} is not a valid model id")
        return name

    def short(self) -> str:
        return self.split("/")[-1]


class CommandId(Id):
    pass


class TruncatingString(str):
    truncate_length: int = -1

    @classmethod
    def __get_pydantic_core_schema__(
        cls,
        source_type: Any,  # pyright: ignore[reportAny]
        handler: GetCoreSchemaHandler,
    ) -> CoreSchema:
        return core_schema.no_info_after_validator_function(
            cls,  # type: ignore[arg-type]
            handler(str),
        )

    def __repr__(self) -> str:
        tl = type(self).truncate_length
        return (
            f"<{type(self).__name__}: {self[:tl] + '...' if len(self) > tl else self}>"
        )
