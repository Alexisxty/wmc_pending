# third_party

This repository does not vendor LLaMA-Factory source code.

Training scripts expect a separate LLaMA-Factory checkout on the training
server. The known framework revision is recorded in:

```text
third_party/LLaMA-Factory.VERSION
```

If your training server uses a different checkout path, update the path
variables at the top of the experiment shell scripts before submitting jobs.
