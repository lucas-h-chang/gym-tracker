-- Native five-minute experiment only. Existing collection/shadow/serving objects untouched.
begin;
create table public.native_five_minute_forecasts (
    issue_tick timestamptz primary key,
    issue_at timestamptz not null,
    computed_at timestamptz not null,
    inserted_at timestamptz not null default now(),
    payload jsonb not null check (
        jsonb_typeof(payload) = 'object'
        and coalesce(payload->'policy'->>'id', '') = 'native-elapsed-5m-v1'
        and payload ? 'policy_hash' and payload ? 'model_hash'
        and payload ? 'forecasts' and payload ? 'inputs'
        and payload ? 'target_horizon_supported'
    ),
    check (mod(extract(epoch from issue_tick), 300) = 0
        and issue_at >= issue_tick and issue_at < issue_tick + interval '5 minutes'
        and computed_at >= issue_at)
);
comment on table public.native_five_minute_forecasts is
    'Native elapsed-time experimental predictions at 5-minute target spacing; captured production and matched 5m/10m/15m input controls. Never consumed by production. Targets are PT minutes, not quarter-hour slots.';
alter table public.native_five_minute_forecasts enable row level security;
revoke all on public.native_five_minute_forecasts from public, anon, authenticated, service_role;
grant select, insert on public.native_five_minute_forecasts to service_role;
insert into public.schema_migrations(version, name) values ('020', 'native_five_minute_shadow');
commit;
notify pgrst, 'reload schema';
