-- Run once in the Supabase SQL editor. Safe to run again.

create table if not exists public.predictions (
    symbol            text not null,
    prediction_date   date not null,
    target_date       date not null,
    today_close       double precision not null,
    predicted_close   double precision not null,
    predicted_return  double precision,
    predicted_direction text not null check (predicted_direction in ('UP', 'DOWN')),
    -- Filled in once the target day has closed.
    actual_date       date,
    actual_close      double precision,
    actual_return     double precision,
    actual_direction  text check (actual_direction in ('UP', 'DOWN', 'FLAT')),
    direction_correct boolean,
    primary key (symbol, prediction_date)
);

create index if not exists predictions_target_date_idx on public.predictions (target_date);

-- One row per day, so the dashboard never downloads the full history.
create or replace view public.accuracy_daily with (security_invoker = true) as
select
    target_date,
    count(*)                                              as evaluated,
    count(direction_correct)                              as directional,
    count(*) filter (where direction_correct)             as correct,
    avg(abs(predicted_close - actual_close))              as mae,
    avg(abs(predicted_close - actual_close) / nullif(actual_close, 0)) as mape
from public.predictions
where actual_close is not null
group by target_date;

-- Anyone may read. Only the daily job's secret key, which bypasses row level
-- security, can write.
alter table public.predictions enable row level security;
drop policy if exists "Public read" on public.predictions;
create policy "Public read" on public.predictions for select to anon, authenticated using (true);

revoke insert, update, delete, truncate on public.predictions from anon, authenticated;
grant select on public.predictions, public.accuracy_daily to anon, authenticated;
grant select, insert, update on public.predictions to service_role;
