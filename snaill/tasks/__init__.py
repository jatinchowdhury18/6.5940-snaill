from ..task import Task
from .same_s import SameSTask
from .wavenet import WaveNetTask

TASKS: dict[str, type[Task]] = {"wavenet": WaveNetTask, "same_s": SameSTask}


def get_task(name: str, **kwargs) -> Task:
    return TASKS[name](**kwargs)
