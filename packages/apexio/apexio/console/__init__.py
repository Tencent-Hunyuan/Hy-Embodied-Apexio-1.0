"""apexio console: subscribes to the public time-series stream and renders the timeline of
``apexio.stream.diagnostics`` as a visual panel.

Boundary: the stream is read-only except for operator events and commands. It imports no other apexio
component and depends only on ``apexio.stream`` and ``apexio.routing``. So it can connect to a live
hub (``RemoteStream``) and can also run offline against a recorded session.
"""
