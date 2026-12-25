-- Backfill profiles for every existing Supabase Auth account. Phone-only
-- accounts may not have an email address, so profiles.email is nullable.
alter table public.profiles alter column email drop not null;

insert into public.profiles (id, email, display_name)
select
  users.id,
  users.email,
  coalesce(users.raw_user_meta_data ->> 'display_name', users.raw_user_meta_data ->> 'full_name')
from auth.users as users
on conflict (id) do nothing;

create or replace function public.set_updated_at()
returns trigger
language plpgsql
set search_path = ''
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists profiles_set_updated_at on public.profiles;
create trigger profiles_set_updated_at
before update on public.profiles
for each row execute function public.set_updated_at();

drop trigger if exists projects_set_updated_at on public.projects;
create trigger projects_set_updated_at
before update on public.projects
for each row execute function public.set_updated_at();

drop policy if exists "Users can update own profile" on public.profiles;
create policy "Users can update own profile"
on public.profiles for update
using (auth.uid() = id)
with check (auth.uid() = id);

revoke update on table public.profiles from authenticated;
grant update (display_name, avatar_url) on table public.profiles to authenticated;

drop policy if exists "Users can update own project assets" on storage.objects;
create policy "Users can update own project assets"
on storage.objects for update
using (
  bucket_id = 'project-assets'
  and (storage.foldername(name))[1] in (
    select projects.id::text from public.projects where projects.owner_id = auth.uid()
  )
)
with check (
  bucket_id = 'project-assets'
  and (storage.foldername(name))[1] in (
    select projects.id::text from public.projects where projects.owner_id = auth.uid()
  )
);

drop policy if exists "Users can delete own project assets" on storage.objects;
create policy "Users can delete own project assets"
on storage.objects for delete
using (
  bucket_id = 'project-assets'
  and (storage.foldername(name))[1] in (
    select projects.id::text from public.projects where projects.owner_id = auth.uid()
  )
);
