Run Records, Warm Service and Optional MCP (`sft_wick.mcp`)
=============================================================

``sft_wick.workflow.record`` captures reproducible ``RunRecord`` artifacts
for ``sft-wick verify``. ``sft-wick serve`` exposes a local owner-only
Unix-socket warm service. Install ``sft-wick[mcp]`` for the ``sft-wick-mcp``
stdio server, which runs the same warm workflow engine in its own process.
It needs no separately running socket service.

.. automodule:: sft_wick.workflow.record
   :members:
   :undoc-members:
   :show-inheritance:

See :doc:`../user_guide/workflow` for recording, replay, and local service
configuration.
