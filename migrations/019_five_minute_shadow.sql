-- Additive backend-only shadow archive. No production object changes.
begin;
create table public.five_minute_shadow_forecasts (
    issue_tick timestamptz primary key,
    issue_at timestamptz not null,
    computed_at timestamptz not null,
    inserted_at timestamptz not null default now(),
    payload jsonb not null check (
        jsonb_typeof(payload) = 'object'
        and payload ? 'policy' and coalesce(payload->'policy'->>'id', '') = 'carry-5m-blocks-v1'
        and payload ? 'policy_hash' and payload ? 'carry_hash'
        and payload ? 'forecasts' and payload ? 'inputs'
    ),
    check (mod(extract(epoch from issue_tick), 300) = 0
        and issue_at >= issue_tick and issue_at < issue_tick + interval '5 minutes'
        and computed_at >= issue_at)
);
comment on table public.five_minute_shadow_forecasts is
    'Prospective 5m carry shadow; same-input 15m cadence control and captured published production. Never a serving/training input. Immutable first issue per tick.';
alter table public.five_minute_shadow_forecasts enable row level security;
revoke all on public.five_minute_shadow_forecasts from public, anon, authenticated, service_role;
grant select, insert on public.five_minute_shadow_forecasts to service_role;
insert into public.schema_migrations(version, name) values ('019', 'five_minute_shadow');
commit;
notify pgrst, 'reload schema';
