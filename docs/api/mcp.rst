Run Records, Warm Service and Optional MCP (`sft_wick.mcp`)
=============================================================

``sft_wick.workflow.record`` captures reproducible ``RunRecord`` artifacts
for ``sft-wick verify``. ``sft-wick serve`` exposes a local owner-only
Unix-socket warm service, and ``pip install 'sft-wick[mcp]'`` provides the
``sft-wick-mcp`` stdio server layered over that service.

.. automodule:: sft_wick.workflow.record
   :members:
   :undoc-members:
   :show-inheritance:

.. automodule:: sft_wick.mcp
   :members:
   :undoc-members:
   :show-inheritance:
