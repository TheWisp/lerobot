"""Version of computed FLASH results, independent of file/plan schemas.

Increment for changes to frame processing, grouping, association, pose fitting,
fusion or persisted display evidence. Settings are compared separately. Missing
versions are legacy results, never evidence that the current code produced them.
"""

# 2: with the filter on, the fallback pose is the group's, never the prediction.
# 3: an image that shows too little of the stored surface changes nothing.
PIPELINE_VERSION = 3


def is_current(result):
    return type(result.get("pipeline_version")) is int and result["pipeline_version"] == PIPELINE_VERSION
