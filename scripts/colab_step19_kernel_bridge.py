"""Keep one official Colab kernel connection open for the trusted controller."""
import json
import os
import sys
from pathlib import Path

from colab_cli.auth import AuthProvider
from colab_cli.common import State
from colab_cli.runtime import ColabRuntime


def send(message):
    print(json.dumps(message, allow_nan=False), flush=True)


def main():
    session_name = sys.argv[1] if len(sys.argv) > 1 else "spark-step19-validation"
    directory = Path.home() / ".local/share/spark-colab-cli"
    os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = str(directory / "step19-google-auth/application_default_credentials.json")
    state = State()
    state.auth_provider = AuthProvider.ADC
    state.config_path = str(directory / "step19-sessions.json")
    session = state.get_session(session_name)

    def kernel_started(kernel_id):
        session.kernel_id = kernel_id
        state.store.add(session)

    def session_started(session_id):
        session.session_id = session_id
        state.store.add(session)

    runtime = None
    try:
        for line in sys.stdin:
            request = json.loads(line)
            try:
                if runtime is None:
                    session = state.get_session(session_name)
                    runtime = ColabRuntime(session.url, session.token,
                                           kernel_id=session.kernel_id, session_id=session.session_id,
                                           on_kernel_started=kernel_started, on_session_started=session_started)
                outputs = runtime.execute_code(request["code"], timeout=request["timeout"])
                errors = [row.get("ename", "Error") + ": " + str(row.get("evalue", ""))[:250]
                          for row in outputs if row.get("output_type") == "error"]
                result_lines = [line.removeprefix("SPARK_RESULT ") for output in outputs
                                if output.get("output_type") == "stream" and output.get("name") == "stdout"
                                for line in output["text"].splitlines() if line.startswith("SPARK_RESULT ")]
                if errors or len(result_lines) != 1:
                    send({"error": errors[-1] if errors else "Expected one Colab result"})
                else:
                    send({"result": json.loads(result_lines[0])})
            except Exception as error:
                if runtime is not None:
                    runtime.stop()
                    runtime = None
                send({"error": type(error).__name__ + ": kernel transport error"})
    finally:
        if runtime is not None:
            runtime.stop()


if __name__ == "__main__":
    main()
