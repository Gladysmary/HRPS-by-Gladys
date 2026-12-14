"""Start the Hospital Revenue Prediction System.

    python run.py

By default the server listens on 127.0.0.1 (this computer only), port 5000, with debug OFF.
To serve other computers on the hospital network, put it behind HTTPS (see README.md) and set
    HRPS_HOST=0.0.0.0  HRPS_HTTPS=1
"""

import os

from app import create_app

if __name__ == "__main__":
    host = os.environ.get("HRPS_HOST", "127.0.0.1")
    port = int(os.environ.get("HRPS_PORT", "5000"))
    if host != "127.0.0.1" and os.environ.get("HRPS_HTTPS") != "1":
        print("WARNING: serving to the network without HTTPS. Passwords and hospital data would travel "
              "unencrypted. See README.md: HTTPS is required for network use.")
    app = create_app()
    print(f"Hospital Revenue Prediction System: open http://{host}:{port} in a browser (Ctrl+C to stop)")
    app.run(host=host, port=port, debug=False, threaded=True)
