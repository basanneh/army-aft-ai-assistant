#!/usr/bin/env bash
# AFT-012 database initialization: pgvector, the runtime role and its schema.
#
# The postgres image runs this once, as the bootstrap superuser, when the data
# volume is empty. On an existing volume it is skipped; run it by hand instead
# (idempotent, see README "Database"):
#
#   docker compose exec -u postgres db /docker-entrypoint-initdb.d/01-init-aft.sh
#
# Layout:
#   schema "extensions"  owned by the administrator; holds the vector extension
#   schema "aft"         owned by the runtime role (AFT-013 tables go here)
#   schema "public"      no CREATE for anyone but its owner
# The runtime role's search_path is "aft, extensions", so the vector type and
# its operators resolve without qualification.
#
# Secrets: passwords are read inside psql with \getenv and interpolated as
# quoted literals, so they never appear on a command line. Shell tracing and
# SQL echo are off. The CREATE ROLE statement still carries the password to
# the server, so a failing statement can appear in the server log; see the
# README's security limitations.
#
# An existing runtime role is verified, never altered: its password is not
# reset (changing .env does not rotate it) and an unexpectedly privileged role
# stops initialization with an error.

set -Eeuo pipefail
set +x

: "${POSTGRES_USER:?POSTGRES_USER is not set}"
: "${POSTGRES_DB:?POSTGRES_DB is not set}"
: "${AFT_DB_APP_USER:?AFT_DB_APP_USER is not set}"
: "${AFT_DB_APP_PASSWORD:?AFT_DB_APP_PASSWORD is not set}"

# A plain lowercase identifier keeps quoting predictable and errors readable.
if [[ ! "$AFT_DB_APP_USER" =~ ^[a-z_][a-z0-9_]{0,62}$ ]]; then
    echo "aft-init: AFT_DB_APP_USER must be a lowercase identifier" >&2
    exit 1
fi
if [[ "$AFT_DB_APP_USER" == "$POSTGRES_USER" ]]; then
    echo "aft-init: the runtime role must differ from the administrator role" >&2
    exit 1
fi

psql -X -q -v ON_ERROR_STOP=1 --no-password \
    --username "$POSTGRES_USER" --dbname "$POSTGRES_DB" <<'SQL'
\getenv app_user AFT_DB_APP_USER
\getenv app_password AFT_DB_APP_PASSWORD
\getenv db_name POSTGRES_DB
SELECT set_config('aft_init.app_user', :'app_user', false) \g /dev/null

-- 1. pgvector, in a schema only the administrator controls.
CREATE SCHEMA IF NOT EXISTS extensions;
CREATE EXTENSION IF NOT EXISTS vector SCHEMA extensions;
DO $$
BEGIN
    IF (SELECT r.rolsuper FROM pg_namespace n JOIN pg_roles r ON r.oid = n.nspowner
        WHERE n.nspname = 'extensions') IS NOT TRUE THEN
        RAISE EXCEPTION 'schema "extensions" is not owned by a superuser';
    END IF;
    IF (SELECT n.nspname FROM pg_extension e JOIN pg_namespace n ON n.oid = e.extnamespace
        WHERE e.extname = 'vector') IS DISTINCT FROM 'extensions' THEN
        RAISE EXCEPTION 'extension "vector" exists outside schema "extensions"';
    END IF;
END
$$;

-- 2. The runtime role: created once, never altered afterwards.
SELECT NOT EXISTS (SELECT 1 FROM pg_roles WHERE rolname = :'app_user') AS create_role \gset
\if :create_role
CREATE ROLE :"app_user" LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOREPLICATION
    NOBYPASSRLS PASSWORD :'app_password';
\echo aft-init: created the runtime role
\else
\echo aft-init: the runtime role already exists; verifying it (password unchanged)
\endif

DO $$
DECLARE
    app text := current_setting('aft_init.app_user');
    r pg_roles%ROWTYPE;
BEGIN
    SELECT * INTO r FROM pg_roles WHERE rolname = app;
    IF NOT r.rolcanlogin OR r.rolsuper OR r.rolcreatedb OR r.rolcreaterole
       OR r.rolreplication OR r.rolbypassrls THEN
        RAISE EXCEPTION 'role % has unexpected attributes (it must be a plain login role)', app;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_auth_members WHERE member = r.oid) THEN
        RAISE EXCEPTION 'role % is a member of other roles; refusing to use it', app;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_database WHERE datdba = r.oid) THEN
        RAISE EXCEPTION 'role % owns a database; refusing to use it', app;
    END IF;
    IF EXISTS (SELECT 1 FROM pg_namespace WHERE nspname = 'aft' AND nspowner <> r.oid) THEN
        RAISE EXCEPTION 'schema "aft" exists but is not owned by %', app;
    END IF;
END
$$;

-- 3. The application schema, owned by the runtime role.
CREATE SCHEMA IF NOT EXISTS aft AUTHORIZATION :"app_user";

-- 4. Privileges: connect and use its own schema; nothing else.
REVOKE ALL ON DATABASE :"db_name" FROM PUBLIC;
GRANT CONNECT, TEMPORARY ON DATABASE :"db_name" TO :"app_user";
REVOKE CREATE ON SCHEMA public FROM PUBLIC;
GRANT USAGE ON SCHEMA extensions TO :"app_user";
ALTER ROLE :"app_user" IN DATABASE :"db_name" SET search_path = aft, extensions;

DO $$
DECLARE
    app text := current_setting('aft_init.app_user');
    db text := current_database();
BEGIN
    IF has_database_privilege(app, db, 'CREATE')
       OR has_schema_privilege(app, 'public', 'CREATE')
       OR has_schema_privilege(app, 'extensions', 'CREATE') THEN
        RAISE EXCEPTION 'role % has CREATE outside schema "aft"; revoke it first', app;
    END IF;
END
$$;

\echo aft-init: done (vector in "extensions", runtime schema "aft")
SQL
