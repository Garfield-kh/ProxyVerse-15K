

from pathlib import Path
LB = Path((__import__("os").environ["V2B_PROJ"] + '/labels'))
CLIP_ARCHIVE = LB / '_clip_archive_v20'
def clip_dir(ds):
    a = CLIP_ARCHIVE / ds
    return a if a.is_dir() else LB / ds
