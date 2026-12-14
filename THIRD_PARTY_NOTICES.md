# Third-party notices

Local Model Config Helper includes material from the projects below. Their licenses apply to that material.

## llmfit

https://github.com/AlexsJones/llmfit

Used in this repository:

- `data/mac_hardware/llmfit_schema.json`: a copy of llmfit's `llmfit-core/data/hardware/schema.json`
  (hardware profile schema), used to validate the profiles in `data/mac_hardware/llmfit_profiles/`.
- `data/models.json`: the fields `name`, `family` and `gguf_sources` come from llmfit's model catalog
  (llmfit 1.1.22).
- `data/llmfit_rankings*.json`: scores produced by running llmfit 1.1.22.

llmfit is under the MIT License:

```
MIT License

Copyright (c) 2026 Alex Jones

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
