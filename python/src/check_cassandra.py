"""Check that Cassandra is reachable. Read-only: creates nothing."""
import os
import time

from cassandra.cluster import Cluster

HOST = os.getenv("CASSANDRA_HOST", "cassandra")
PORT = int(os.getenv("CASSANDRA_PORT", "9042"))
SYSTEM_KEYSPACES = {
    "system", "system_auth", "system_distributed", "system_schema",
    "system_traces", "system_views", "system_virtual_schema",
}


def main(retries: int = 20, delay: int = 10) -> None:
    for attempt in range(1, retries + 1):
        try:
            cluster = Cluster([HOST], port=PORT)
            session = cluster.connect()
            break
        except Exception as exc:  # noqa: BLE001
            print(f"[check] Cassandra not ready ({attempt}/{retries}): {exc.__class__.__name__}")
            time.sleep(delay)
    else:
        raise SystemExit("[check] Could not connect to Cassandra.")

    version = session.execute("SELECT release_version FROM system.local").one().release_version
    keyspaces = [r.keyspace_name for r in session.execute("SELECT keyspace_name FROM system_schema.keyspaces")]
    user_ks = sorted(set(keyspaces) - SYSTEM_KEYSPACES)
    print(f"[check] Connected to Cassandra {version} at {HOST}:{PORT}")
    print(f"[check] User keyspaces: {user_ks or 'none (nothing created yet)'}")
    cluster.shutdown()


if __name__ == "__main__":
    main()
