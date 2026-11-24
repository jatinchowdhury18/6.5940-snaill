from ..task import Task
from .wavenet import WaveNetTask

TASKS: dict[str, type[Task]] = {"wavenet": WaveNetTask}


def get_task(name: str, **kwargs) -> Task:
    return TASKS[name](**kwargs)
