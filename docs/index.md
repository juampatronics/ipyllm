# ipyllm

`ipyllm` is an IPython extension for discussing your live Python session with
models supported by the [`llm` package](https://llm.datasette.io/). Ask
questions about your variables or REPL history, request plots, and have the
model run code in the active IPython shell. Reference local files with `@path`
to bring code, data, or images into the conversation (`@` autocompletes file
and directory names, and `@@` fuzzy-searches the whole tree). It also works inside a live
script: drop a debugging session with `ipyllm.embed()` to bring a coding
assistant into that function's local scope.

Start with the [installation guide](installation.md), then see
[usage and commands](usage.md).

!!! warning "Code runs with your permissions"
    Model-requested code executes in the live Python process. It is not
    sandboxed and can access files, the network, and session objects. Enable
    approval when you want to review code before execution; approval is not a
    security boundary.

!!! tip "There is a contained setup"
    Run the session inside a [Docker sandbox](https://docs.docker.com/ai/sandboxes/)
    and model-executed code is confined to an isolated microVM: the host
    filesystem beyond the workspace, the network, and your credentials stay
    out of its reach. See [Sandboxing ipyllm](https://juampatronics.com/posts/sandboxing_ipyllm/)
    for the approach, its verification, and its limits.
