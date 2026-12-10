from ..task import Task
from .brave import BraveTask
from .same_s import SameSTask
from .wavenet import WaveNetTask

TASKS: dict[str, type[Task]] = {"wavenet": WaveNetTask, "same_s": SameSTask, "brave": BraveTask}


def get_task(name: str, **kwargs) -> Task:
    return TASKS[name](**kwargs)
