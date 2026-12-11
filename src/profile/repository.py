import json
import os
import tempfile
from pathlib import Path
from typing import TypeAlias

from src.profile.models import CandidateProfile

JSONValue: TypeAlias = (
    None | bool | int | float | str | list["JSONValue"] | dict[str, "JSONValue"]
)
FactPath: TypeAlias = tuple[str | int, ...]
DEFAULT_PROFILE_PATH = (
    Path(__file__).resolve().parents[2] / "data" / "master_profile" / "profile.json"
)


def _preserve_verification(new: JSONValue, old: JSONValue = None) -> JSONValue:
    if isinstance(new, dict):
        if set(new) == {"value", "verified"}:
            old_fact = old if isinstance(old, dict) else {}
            return {
                "value": new["value"],
                "verified": old_fact.get("value") == new["value"]
                and old_fact.get("verified") is True,
            }
        old_dict = old if isinstance(old, dict) else {}
        return {
            key: _preserve_verification(value, old_dict.get(key))
            for key, value in new.items()
        }
    if isinstance(new, list):
        old_list = old if isinstance(old, list) else []
        return [
            _preserve_verification(
                value, old_list[index] if index < len(old_list) else None
            )
            for index, value in enumerate(new)
        ]
    return new


class ProfileRepository:
    """Local, single-writer JSON storage; verification is an explicit action."""

    def __init__(self, path: Path = DEFAULT_PROFILE_PATH) -> None:
        if path.suffix.lower() != ".json":
            raise ValueError("Profile storage must use a JSON file")
        self.path = path

    def load(self) -> CandidateProfile:
        return CandidateProfile.model_validate_json(
            self.path.read_text(encoding="utf-8")
        )

    def create(self, profile: CandidateProfile) -> CandidateProfile:
        data = _preserve_verification(profile.model_dump(mode="json"))
        result = CandidateProfile.model_validate_json(json.dumps(data))
        self._write(result, create=True)
        return result

    def update(self, profile: CandidateProfile) -> CandidateProfile:
        previous = self.load()
        data = _preserve_verification(
            profile.model_dump(mode="json"), previous.model_dump(mode="json")
        )
        result = CandidateProfile.model_validate_json(json.dumps(data))
        self._write(result)
        return result

    def set_verified(
        self, path: FactPath, expected_value: JSONValue, *, verified: bool
    ) -> CandidateProfile:
        if not path or type(verified) is not bool:
            raise ValueError(
                "A fact path and boolean verification decision are required"
            )
        data: JSONValue = self.load().model_dump(mode="json")
        current = data
        try:
            for part in path:
                if isinstance(current, dict) and isinstance(part, str):
                    current = current[part]
                elif isinstance(current, list) and type(part) is int and part >= 0:
                    current = current[part]
                else:
                    raise ValueError("Fact path does not identify a profile fact")
        except (KeyError, IndexError) as exc:
            raise ValueError("Fact path does not identify a profile fact") from exc
        if not isinstance(current, dict) or set(current) != {"value", "verified"}:
            raise ValueError("Fact path does not identify a profile fact")
        if json.dumps(current["value"], sort_keys=True) != json.dumps(
            expected_value, sort_keys=True
        ):
            raise ValueError("Fact has changed since it was reviewed")
        current["verified"] = verified
        result = CandidateProfile.model_validate_json(json.dumps(data))
        self._write(result)
        return result

    def _write(self, profile: CandidateProfile, *, create: bool = False) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        text = profile.model_dump_json(indent=2) + "\n"
        fd, temporary_name = tempfile.mkstemp(
            prefix=".profile-", suffix=".tmp", dir=self.path.parent
        )
        temporary = Path(temporary_name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as file:
                file.write(text)
                file.flush()
                os.fsync(file.fileno())
            if create:
                os.link(temporary, self.path)
            else:
                os.replace(temporary, self.path)
        finally:
            temporary.unlink(missing_ok=True)
