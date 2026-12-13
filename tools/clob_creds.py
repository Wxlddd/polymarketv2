"""Create (or re-derive) Polymarket CLOB API credentials from the wallet private key.

    uv run --with py-clob-client python tools/clob_creds.py [polykey.env] [clob_creds.env]

Reads the raw 0x... private key from the first file (only its signature is sent to
clob.polymarket.com, never the key), writes CLOB_API_KEY/SECRET/PASSPHRASE to the
second file and prints only the key names. Both files are gitignored.
"""
import sys

from py_clob_client.client import ClobClient

key_file = sys.argv[1] if len(sys.argv) > 1 else "polykey.env"
out_file = sys.argv[2] if len(sys.argv) > 2 else "clob_creds.env"

pk = open(key_file).read().strip()
assert pk.startswith("0x") and len(pk) == 66, "expected a 0x + 64 hex private key"

creds = ClobClient("https://clob.polymarket.com", key=pk, chain_id=137).create_or_derive_api_creds()
with open(out_file, "w") as f:
    f.write(f"CLOB_API_KEY={creds.api_key}\nCLOB_API_SECRET={creds.api_secret}\n"
            f"CLOB_API_PASSPHRASE={creds.api_passphrase}\n")
print(f"wrote CLOB_API_KEY, CLOB_API_SECRET, CLOB_API_PASSPHRASE to {out_file}")
