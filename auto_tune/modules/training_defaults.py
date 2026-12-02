"""Single authoritative defaults for a new ordinary training run.

The configuration file still wins whenever it carries an explicit value; these
are the values used when it does not. Keeping one copy prevents the HTML form,
the API fallback and the HPO draft from silently disagreeing (the on-site
small-budget configuration that shipped earlier must be migrated explicitly, not
by editing one fallback in the page while the server keeps using another).
"""

DEFAULT_MODEL = "yolov8m.pt"
DEFAULT_EPOCHS = 100
DEFAULT_IMGSZ = 640
DEFAULT_BATCH = 16

# HPO search trials keep their own independent epoch budget; only the image
# size shares the delivery default.
DEFAULT_HPO_IMGSZ = 640
DEFAULT_HPO_BATCH = 16
