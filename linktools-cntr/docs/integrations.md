# Container integrations

`integrations` returns declarations or a finite, ordered composition of declarations.
Lists and tuples may be nested; declaration dictionaries and string identifiers
are not accepted. Each declaration identifies its consumer. Consumers read the
complete installed snapshot, even for partial operations. Unknown consumer names
are errors; known optional consumers that are absent do not consume declarations.

```python
from linktools.core import ConfigRef
from linktools.cntr import Integrations
from linktools.cntr.ext import ResolvedSite, Flare, Nginx, load_nginx_url, load_port_url
from linktools.decorator import cached_property


@cached_property
def integrations(self) -> "Integrations":
    return [
        Nginx.site(
            ConfigRef("APP_DOMAIN"),
            proxy="http://app:8080",
            auth=Nginx.Auth(enabled=None, bypass=(r"^/public/",)),
        ),
        Flare.public("App", "apps", "Application", load_nginx_url(ResolvedSite.find(self))),
        Flare.container(
            "App direct", "apps",
            load_port_url(ConfigRef("APP_PORT", type=int, default=0), https=False),
        ),
    ]
```

`Nginx`, `Flare`, and `Authelia` provide the declaration factories.
`Nginx.site(...)` returns a `Nginx`; `Flare.public(...)`, `Flare.container(...)`,
and `Flare.bookmark(...)` return a `Flare`.
Import consumer-specific declarations, URL factories, and `endpoint` only from
`linktools.cntr.ext`; they are not re-exported from `linktools.cntr`.
The generic `Integration` and `Integrations` contracts are available from
`linktools.cntr`. `Integration` declares only the public `consumer` name.
`Nginx.consumer` is `"nginx"`; `Flare.consumer` is `"flare"`.
New consumer-specific subclasses set their own `consumer` name.

`Integrations` accepts a declaration, list/tuple composition, or finite top-level
iterator. The manager freezes each producer's leaves once per command without
resolving lazy fields. Return reusable lists/tuples when a cached declaration may
be read again; do not reuse an exhausted generator.

The nginx container owns one command-local `sites` mapping from original Nginx
objects to `ResolvedSite` views. `ResolvedSite.collect(manager)` rejects repeated
site objects. `ResolvedSite.find(producer, reference=None)` returns a ConfigLazy reference to an original
Nginx declaration or an endpoint tuple containing exactly one such declaration.
A reference belongs to one producer; reconstructing an equivalent endpoint is not
a reference. Omission is allowed only when the producer has exactly one declared
site, including disabled sites. The manager has no nginx-specific index.
The generic `iter_integrations` yields `(producer, declaration)` for installed
consumers. No dictionary key, generated filename or render ordinal is an author identity.

Navigation is an independent `Flare` declaration. Pass
`load_nginx_url(ResolvedSite.find(self))` to use the unique site's lazy URL.
An explicit URL stays unchanged; `None`, `""`, or an omitted standalone URL skips the
navigation entry. Within endpoint extensions, an omitted application URL inherits that site URL. No URL is inherited from a neighboring nginx declaration.
The link's category is presentation metadata, not an authentication policy;
there is no `public` site boolean. A site without a `Flare` declaration creates
no navigation.

Standalone `Flare` values in the list supply independent navigation entries.
Use `Flare.public(name, icon, desc, url)` for application entries; their
descriptions are included in `apps.yml`. Use
`Flare.bookmark(name, icon, url, category="tool")` for bookmarks, which do not
need an application description. A custom string category creates a bookmark
group with that ID and title. The standard IDs `private`, `container`, and
`other` use their predefined titles and orders; omitting `category` uses `other`.
`Flare.container(name, icon, url, *, desc=None)` is shorthand for
`Flare.bookmark(name, icon, url, category="container", desc=desc)`, using the standard
`Internal` bookmark group. Its optional URL follows the same explicit
`None`/empty/omitted behavior as other Flare declarations.
Both factories retain an optional `desc` on the declaration, defaulting to the
name when omitted or empty; bookmark output does not include descriptions.

Pass the internal category value created by
`Flare.category(name, desc=None, *, apps=False, order=None)` instead of a string
to customize a bookmark group's title or order. Custom categories default to
their ID as the title and order 100; smaller order values come first. Calling
`Flare.category` with only a standard bookmark ID selects its predefined group.
Explicit category metadata determines the output area and ordering.
For example:

```python
from linktools.cntr.ext import Flare

tools = Flare.category("tool", "Tools", order=5)

Flare.public("App", "apps", "Application", "https://app.example.com")
Flare.bookmark("Docs", "book", "https://docs.example.com", category=tools)
Flare.bookmark("Team", "account", "https://team.example.com", category="team")
```

`apps=True` writes links to `apps.yml`; other categories write to `bookmarks.yml`.
The standard public category declares `apps=True`; the standard bookmark
categories declare orders 10 (`private`), 20 (`container`), and 30 (`other`).
Custom bookmark categories default to order 100 and can override it to appear
before or between the standard categories. Equal orders keep first-seen category
order. A custom app category created with `Flare.category(..., apps=True)` is
callable as `category(name, icon, desc, url)` to create application links.
`Flare.bookmark` requires a bookmark category; app categories are rejected.
The old `ExposeCategory` and `ExposeLink` names are removed; use `Nginx` and
`Flare` factories for declarations. `NginxSite`, `FlareLink`, and `FlareCategory`
are not public exports. The former `exposes` property
and `self.expose_*` helpers are removed without aliases or fallbacks.
Links keep their category, name, icon, description and lazy URL; direct-port,
external and non-HTTP links do not need an nginx site. Flare preserves container
`order` (and snapshot order for ties), then declaration order within each
producer. App links keep traversal order across all app categories;
category `order` applies to bookmark categories. Links within each bookmark
category keep traversal order. Flare reads only explicit declarations through
`iter_integrations("flare")`. It skips empty URLs and rejects conflicting
descriptions, output areas, or orders for the same category ID. A site
without navigation still generates a proxy. The former registration arguments,
`write_nginx_conf`, `load_exist_nginx_url`, and `append_ssl_domains` are removed.
When migrating a legacy `write_nginx_conf(..., auth_enable=False)` call,
set `Nginx.site(..., auth=False)` explicitly to retain its no-auth behavior.
`auth=None` now inherits `NGINX_AUTH_ENABLED`; HTTP-only and public
sites must use `auth=False` when global authentication is enabled.
Migrate callers and templates together; there is no compatibility wrapper.

## Configuration declarations and values

Container and manager `fields` declare configuration fields and defaults;
`config` is the shared Config instance that resolves their values.
`environ.config` retains its existing meaning. `register_fields()` registers a
container's normal fields at the existing loader/preparation boundaries.
`extra_fields` describes additional fields computed on demand, such as selected
DNS-provider credentials. Reading or registering normal fields does not evaluate
these extras; their existing consumers still control evaluation and registration.

Migrate `configs` to `fields`, `env_config` to `config`, `extend_configs` to
`extra_fields`, and `register_configs()` to `register_fields()`. No old aliases
remain. Configuration keys, namespaces, ConfigField/ConfigRef semantics and
persistent values are unchanged.

## Primary endpoints and explicit extensions

`endpoint` is a pure function returning ordinary declarations for the producer's
site. Its flat parameters configure the site; it has no identity,
display metadata, default navigation, public_url override, or OIDC callback parameters. Native nginx
options, including templates, headers and capability inheritance, are forwarded
without changing their semantics.

```python
from linktools.cntr.ext import Authelia, Flare, endpoint, load_port_url
from linktools.core import ConfigRef

return endpoint(
    self,
    domain=ConfigRef("APP_DOMAIN"),
    proxy="http://app:8080",
    extensions=[
        Flare.links(
            Flare.public(),
            Flare.container(url=load_port_url(ConfigRef("APP_PORT", type=int, default=0), https=True)),
            name="App", icon="apps", desc="Application",
        ),
        Authelia.access(policy="one_factor"),
        Authelia.oidc(
            redirect_uris=("{base_url}/sso/callback",),
        ),
    ],
)
```

Return `endpoint(...)` directly when it is the only entry; use an array when
there are additional sibling declarations. Both `endpoint` and `Flare.links` return plain tuples. Nested lists/tuples are
flattened in order by the same generic declaration iterator used by Manager.
They can be array elements without `*`. Dictionaries, strings and nested
arbitrary iterables are not declaration compositions. Existing finite top-level iterable
producers remain supported and are frozen once.

`Flare.links(*links, name=..., icon=..., desc=...)` copies Flare declarations,
filling only omitted display fields. Explicit values, including `None` and empty
strings, are not replaced. Description `None`/empty retains the ordinary fallback
to the effective name. Category identity and title never inherit display fields.
An emitted link must have a name and icon; disabled URLs are skipped first.

Only application links (`apps=True`) with an omitted URL inherit an endpoint's
lazy public URL. Explicit URLs, `None`, and empty strings are retained. Container
and other bookmarks always own their URLs. Without a Flare extension an endpoint
does not appear in navigation. Display metadata remains entirely within Flare;
multiple uses copy declarations without modifying the original values.

Extension URLs are declarative; `extensions` is a list/tuple, not a callback:

```python
from linktools.cntr.ext import Authelia, Flare, load_nginx_url
from linktools.core import ConfigRef

extensions=[
    Flare.public("Mihomo", "server", "Dashboard", url=load_nginx_url(
        path="/ui/metacubexd/#/setup",
        queries={"hostname": ConfigRef("MIHOMO_DOMAIN"),
                 "port": ConfigRef("NGINX_DEFAULT_PORT"),
                 "secret": ConfigRef("MIHOMO_SECRET")},
    )),
    Authelia.oidc(("{base_url}", "{base_url}/callback",
                   "http://portainer.local:9000")),
]
```

The endpoint binds the lazy `base_url` format argument for Flare URLs and OIDC callbacks.
OIDC path-only references are not completed from the endpoint.
Relative Flare references use standard `urljoin` semantics, preserving query/fragment
structure. URL fields use standard `str.format(base_url=...)` before final URL validation.
`{base_url}` means the site's exact base URL and preserves
its existing trailing slash, whereas `/` explicitly selects the origin root with
a trailing slash. Independent absolute URLs do not evaluate the lazy site URL unless their format
fields use it. Standard conversions, format specifications and escaped braces
are supported; unknown fields and malformed formats raise their normal errors.
The endpoint template parameter is named `base_url`; the outer Flare `url` field
still denotes the final link. The former `url` parameter is not an alias.
ConfigFormat resolves its explicit arguments first. Non-URL metadata and nginx
configuration fields are not formatted by this URL step.

Values remain lazy until consumed. Use `load_nginx_url` for site-dependent URLs
with query values: it checks the site's URL before resolving `queries`, so a
disabled site leaves those values unread. For a site inheriting the global HTTPS
setting, NGINX_DEFAULT_PORT already selects the corresponding HTTP/HTTPS port;
an explicit override of that configuration key is honored. Here the omitted
reference binds to this endpoint's site, even when the producer declares multiple
endpoints. Each copied Flare declaration keeps its own binding. Outside endpoint
Flare URLs, pass an explicit ResolvedSite.find reference; an unbound omitted
reference raises ConfigError without reading paths or queries. A custom `ConfigLazy`
that constructs a relative URL may resolve its query values before the endpoint
discovers that its site is disabled. Relative URLs from a disabled site become
empty; explicit absolute URLs remain independent. Flare None/empty URLs stay
disabled. OIDC omits empty and incomplete URLs, including scheme-relative
`//host` callbacks, but still rejects non-string values.
OIDC never follows reverse-proxy authentication switches or adds implicit callbacks.
Existing extension lists, tuples and top-level generators remain supported.

Multiple endpoints are ordinary array elements. Cache any endpoint referenced
outside its own extensions, then pass that original object to URL/ACL helpers:

```python
@cached_property
def proxy_endpoint(self):
    return endpoint(self, domain=self.proxy_domain, template=self.get_source_path("proxy.conf"))

@cached_property
def integrations(self):
    return [self.web_endpoint, self.proxy_endpoint]

@cached_property
def proxy_url(self):
    return load_nginx_url(ResolvedSite.find(self, self.proxy_endpoint))
```

Raw ext declarations can still be mixed with endpoint results and grouped links.

## Config-dependent declaration values

Use the core value declarations for fields that need the producer's configuration:

```python
from linktools.core import ConfigFormat, ConfigLazy, ConfigRef
from linktools.cntr.ext import Authelia, Flare, endpoint

app = endpoint(
    self,
    domain=ConfigRef("APP_DOMAIN"),
    proxy=ConfigRef("APP_LOCAL_URL"),
    auth=ConfigLazy(lambda config: not config.get("APP_PUBLIC", type=bool)),
    template_vars={"client_max_body_size": ConfigRef("APP_BODY_LIMIT", default="1m")},
    extensions=[
        Flare.public(ConfigRef("APP_TITLE"), "apps", url=ConfigRef("APP_START_PATH", default="/")),
        Authelia.access(policy=ConfigRef("APP_AUTH_POLICY", default="one_factor")),
        Authelia.oidc((ConfigFormat("{base}/callback", base=ConfigRef("APP_EXTERNAL_URL")),)),
    ],
)
```

`ConfigRef(key, type=None, default=MISSING)` defers `Config.get` with a nonempty
string key or a `ConfigField` with a nonempty string `name` supplied for that read;
`ConfigFormat(format_string, *args, **kwargs)` resolves its explicit arguments
and performs one ordinary `str.format`; `ConfigLazy(func)` calls `func(config)`
for conditional or more complex read-only calculations. All implement the public
`ConfigValue.resolve(config)` hook. The consumption entry point is
`config.resolve(value)`, which also resolves values inside plain dictionaries,
lists and tuples without mutating them. It leaves ordinary strings, callables,
custom objects, dictionary keys and existing `Proxy` values alone.

Constructing or scanning these declarations does not read configuration. Consumers
supply `producer.config`, so one expression can be reused with separate Config
instances. The expressions do not cache results or register fields. Keep schema
and provider declarations in `ConfigField`/`fields`. The URL factories retain
their existing successful-result caching. An inline field can supply its own
provider, cast, validator and default without being registered in the schema.
For example, `ConfigRef(ConfigField("APP_PORT", default="8080", cast=int))`
resolves to an integer even when `APP_PORT` was not declared beforehand.
Unnamed fields belong in `fields`, where the dictionary key supplies their name.
Existing configured values still outrank the field's provider. With the standard
`DefaultSource(schema)`, an existing same-name schema default remains ahead of
the inline field's default. Explicit field reads do not share the name-keyed
resolution memo; named schema lookups and persistent provider caching are unchanged.

`BaseContainer.get_config_later` is removed without an alias. Replace deferred
field reads with `ConfigRef("KEY", type=..., default=...)`; use `ConfigFormat`
or `ConfigLazy` for computed values. Built-in consumers resolve these declarations
with the producer's Config; custom consumers call `config.resolve(value)`.
For an ad-hoc `ConfigField`, pass the field directly to `ConfigRef(field)` to
resolve it without registration. Declare it in `fields` or call `config.define(field)`
when subsequent name-based reads should use that schema. Immediate
`container.get_config(ConfigField(...))` retains its explicit registration behavior.

Nginx resolves only the currently needed field. An absent nginx consumer or empty
server name skips unrelated fields; explicit `auth=False` and `waf=False` skip
those capabilities' global settings and dependent values. Flare resolves the URL
before display metadata and skips empty or incomplete URLs. An endpoint's relative Flare extension
URL is joined to the original site's URL after its explicit value is resolved.
Authelia resolves native fields and callback values before its normal validation;
disabled sites and authentication skip access rules.

Custom consumers can call the public, explicit-context operations:
`Flare.resolve_url(config)`, `Flare.resolve_metadata(config, include_desc=True)`,
`Authelia.resolve_rule(config)`, and `Authelia.resolve_redirect_uris(config)`.
Read the URL before metadata; bookmark output can pass `include_desc=False`.
The old direct declaration properties remain available for legacy values but do
not transparently resolve new ConfigValue declarations.

Keep `template_vars` itself a mapping. Its individual values and explicit top-level general
template arguments may use ConfigValue; unused variables are not resolved.
General template arguments retain their ordinary types when passed as plain
values. To defer a structured argument, use ConfigLazy returning its dictionary,
list or tuple. Configuration variables, `docker_user`, and explicit ConfigValue
arguments use a lazy Proxy adapter that caches each successful value for one render,
so identity tests such as `is none` are not transparent for deferred arguments;
read `config.get(...)` directly when a template needs an exact native value.
Native nginx templates remain single-pass Jinja, and strings inserted by a
ConfigFormat are not formatted or rendered again. ConfigFormat resolves every
explicit parameter, including unused format arguments, so use ConfigLazy when a
branch must avoid a configuration read. Callbacks are trusted Python code for
read-only computation, not secret-generation or persistence hooks.

The nginx resolved-site view and generated output remain command-local snapshots.
Changing a Config does not refresh an already cached site or rendered output.

## Authelia access rules

`Authelia.access(policy="one_factor")` declares native ACL fields for the current
producer's unique site. Inside an endpoint, it binds to that endpoint automatically.
For an external ACL on a multi-site producer, use `site=self.proxy_endpoint`.
Move `Nginx.site(auth_rule=...)` values here. `domain` and `domain_regex` retain
native Authelia meanings, not declaration identities. A missing matcher uses the
site's literal hostname; nonliteral sites require an explicit native matcher.
Only an absent policy uses `AUTHELIA_MIN_AUTH_LEVEL`. Disabled sites and
`auth=False` skip rules before reading lazy data. Declaration order and the final
administrator fallback/default-deny policy remain unchanged.

For a whole lazy rule mapping, pass it positionally: `Authelia.access(lazy_rule)`.
A mapping and keyword rule fields are mutually exclusive; both forms use the same
consumer path. Rules never create clients, secrets, or access outside their native
explicit configuration. OIDC declarations continue to contribute exact absolute
callback URIs independently of navigation and access rules.

## Migrating keyed declarations

Remove dictionary wrappers and `local_id`/`link`/`auth_rule` fields. Use endpoint
extensions for navigation and native Authelia ACLs. Keep explicit URLs, `None`,
and empty strings unchanged. Multi-site references use the original cached
endpoint or Nginx object; single-site references omit the former `"web"` key.
No string-key compatibility lookup or automatic identity migration remains.

The generated site files now form one managed `sites/generated.conf`. Existing
immutable-generation publication switches the complete include set atomically;
old generations remain available to existing rollback models. This does not scan
or delete user files. Internal map names are local symbols for that complete
render, not stable references to use in downstream templates.

## Lazy URL references

Declare domain configuration with `Nginx.domain(container, name=None)`, which
returns a lazy configuration provider. For example:

```python
APP_DOMAIN = ConfigField(provider=Nginx.domain(self))
```

Use this provider for a site's routing name, not to decide whether a public
URL exists. An empty root disables inherited sites. The default root `_` is
an unnamed nginx routing name, not a public hostname. Wildcard routing
requires a configured root and does not prefix an empty root, `_`, or
`localhost`. A private DNS suffix such as `lan` works for HTTP
routes (for example, `safeline.lan`), but not for the built-in HTTPS
certificate.

The built-in HTTPS configuration requires a DNS root such as `example.com`
even when wildcard routing is off. Nginx validates that input before the
certificate build. HTTP route placeholders are not certificate names.
Read the shared `NGINX_ROOT_DOMAIN` field directly in container code and
templates. It preserves HTTP routing values (`""`, `_`, and `localhost`);
they are not certificate names. Use Nginx's DNS validation when a consumer
specifically requires a DNS name, rather than making each consumer interpret
the routing placeholders.

Import the URL factories from `linktools.cntr.ext`:

```python
from linktools.core import ConfigRef
from linktools.cntr.ext import ResolvedSite, load_config_url, load_nginx_url, load_port_url

load_config_url(ConfigRef("APP_URL", type=str, default=None), "ui", queries={"mode": "compact"})
load_port_url(ConfigRef("APP_PORT", type=int, default=0), "ui", https=False)
load_nginx_url(ResolvedSite.find(self), "ui")
```

Config and port URL factories accept values or ConfigValue declarations and
return unbound ConfigLazy values. A string URL is literal, never an implicit
configuration key; use ConfigRef explicitly for configuration lookup and its
cast/default. For example, `load_config_url("https://app.example/ui")` and
`load_port_url(8080, https=False)` work without a URL/port configuration key.
All three helpers accept one optional `path` argument, positionally or by keyword,
and keyword-only `queries`. A path is a string, a sequence of components, or a
ConfigValue producing either; components may also be ConfigValue declarations.
None means no path. Use `path=["ui", "settings"]` for multiple components; strings
remain whole components. There is no variadic-path compatibility. Only
`load_port_url` also accepts keyword-only `https`, a boolean or ConfigValue.

Config and port values resolve through the consuming Config without binding a
container or caching across Config contexts. Empty bases and invalid ports return
an empty URL before resolving paths or queries. Ports must satisfy
`0 < port <= 65535`; HOST and https are read only after the port is valid.
Query encoding and path joining remain owned by the URL utilities.

Nginx URL factories return ConfigValue declarations. An explicit reference is a
ResolvedSite or ConfigValue resolving to one. Inside endpoint Flare extensions,
`load_nginx_url(path="/ui", queries=...)` binds that exact endpoint's base without
inferring a global or unique site. This shorthand is not an OIDC callback
template; use `{base_url}` for callbacks. An unbound reference-free declaration
raises ConfigError without reading paths or queries.

`ResolvedSite.find(producer, reference=None)` returns ConfigLazy without reading
the snapshot. Every Config.resolve performs the lookup; the reference does not
cache a resolved site. For immediate site properties, use
`config.resolve(ResolvedSite.find(producer)).get_url(default="")`.
Use this to get a public main-site URL rather than testing raw root values
such as `("_", "")`. For a producer with multiple sites, pass the original
site declaration as the second argument. Missing, foreign or ambiguous
references raise ConfigError at resolution time.
Declared disabled sites or absent nginx produce an empty URL. There is no
separate synchronous alias.
These factories never register hooks or write configuration.

`BaseContainer.load_config_url`, `load_port_url`, `load_nginx_url`, and the old
exposure mixin are removed; no URL mixin or resolver wrapper replaces them.
General Compose/Dockerfile templates expose the public URL factories as `urls`,
alongside `utils`, so they can use `config.resolve(urls.load_nginx_url(urls.ResolvedSite.find(container)))`. Native nginx
templates retain only the explicit context described below.

## Site values

- `server_name=""` disables the site and unrelated secret/config resolution
- `default_server=True` makes this site the native default server on its HTTP, HTTPS
  (when enabled), and WAF (when enabled) listeners, regardless of its hostname.
  Enabled defaults must not share a listening socket. If none is declared, nginx
  adds one built-in fallback site. `server_name="_"` alone no longer requests
  default behavior; migrate catch-all declarations to `default_server=True`
  (this is separate from `NGINX_ROOT_DOMAIN`)
- `https`, `waf`, and `auth`: `None` inherits, `False` disables, and `True`
  requires the global capability; missing providers fail closed
- Browser authentication requires HTTPS
- `Nginx.Auth.bypass` and `Nginx.Waf.bypass` independently match the normalized main-request
  path without query. A WAF exception preserves application authentication and
  does not change request limits on the origin.
- `Nginx.Auth.headers` is literal data, injected only after actual successful
  authentication; bypass and explicit native auth-off preserve client tokens
- Native access rules belong to `Authelia.access`, independently of request authentication
- Only a single literal hostname implies a public URL. Pattern/default sites
  need an explicit absolute extension URL if they should be linked. Low-level
  `Nginx.site(public_url=...)` remains available for canonical address overrides
  such as a custom Authelia issuer base path; `endpoint` does not expose it.
  Navigation placeholders such as `{{port}}` remain literal
- `cert_domains` declares additional certificate names; `template_vars` owns business
  template variables

## Authelia OIDC callbacks

Declare a callback outside an endpoint with an explicit lazy site reference:

```python
from linktools.cntr.ext import ResolvedSite, Authelia, load_nginx_url

Authelia.oidc(
    redirect_uris=(load_nginx_url(ResolvedSite.find(self), "sso/callback"),),
)
```

`Authelia.oidc` contributes URLs to the existing shared client; it never declares
a second client or changes client IDs, credentials, scopes, or authorization policy.
Use lazy URL/config references to defer evaluation. Empty URLs are omitted,
including URLs derived from disabled optional sites. Relative URLs and URLs without a scheme or host are also omitted at consumption. Callback strings are formatted with the endpoint's lazy public URL before this
validation. Without an endpoint the `base_url` argument is empty. Plain paths are not
expanded. Absolute
callbacks remain even when another site URL is empty.
Declared callbacks must resolve to complete URLs with a scheme and host, and cannot contain
a fragment. Use `{base_url}` within an endpoint,
or `load_nginx_url` or `load_config_url`
to declare full lazy URLs. Flare likewise writes only complete resolved URLs;
independent absolute links do not depend on a public site.
Provider-specific URI rules remain subject to [native Authelia validation](https://www.authelia.com/configuration/identity-providers/openid-connect/clients/#redirect_uris).
Declaration resolution deduplicates exact strings while preserving declaration order,
including case, path, query, and trailing slash differences. The built-in Authelia
consumer sorts the fully resolved and validated callback URLs by their exact strings
for its final `oidc_redirects` tuple, `oidc_client` metadata, and generated YAML.
Producer order and callback declaration order therefore do not affect this allowlist;
the issuer URL has no special first position. URL strings are not normalized.

Move former `Nginx.site(..., oidc_redirects=...)` values to an `Authelia.oidc`
declaration. Replace empty/root-relative site callbacks with explicit lazy public
URLs. Declaring OIDC is independent of reverse-proxy authentication; omit the
declaration itself when an application should not have OIDC.

The built-in Authelia exposes a read-only `oidc_client` mapping with `client_id`,
`client_name`, `client_secret`, `issuer_url`, `authorization_url`, `token_url`,
`userinfo_url`, `user_identifier`, and tuple `scopes`/`redirect_uris`. Consumers
must not mutate or restore historical derived ACL/OIDC settings.

## Request body limits

Template variable declarations are not mutated; ConfigValue values are resolved
only when the template reads their key. The business server template uses an
explicit `client_max_body_size` key when present, otherwise `1m`, matching
nginx's native default. The common proxy snippet does not silently raise that
limit. Configure an individual site's server policy using the existing endpoint
template variables:

```python
endpoint(self, domain=domain, proxy="http://app:8080",
         template_vars={"client_max_body_size": "10m"})
```

Without WAF, the public server applies this value. With WAF, the origin applies
it for both ordinary traffic and explicit bypass routes; the forwarding ingress
does not enforce a second Nginx body-size limit. Sites sharing a hostname merge their explicitly
provided template variables by key for the server template. The same key must
have equal values; different keys coexist and omitted keys do not participate.
For example, an omitted limit and `10m` produce a shared `10m` server limit,
regardless of declaration order. Values use ordinary equality, without unit or
type normalization. Defaults remain in the template, with no injected values.
Each business template still receives its own original variables, but same-name
keys within a hostname must share the same meaning and value. Ordinary-value
conflicts are rejected while merging. When a key contains a ConfigValue, its
values are compared in their respective producer Configs when either a business
or shared server template reads that key; entirely unused deferred keys stay
unread. Each business template still sees only its own declared keys. Declarations are
not mutated. A present key is passed through, so invalid values remain subject
to native nginx validation. Native location directives still override it, including an
explicit `0` (no nginx body-size limit). The former proxy-snippet default was
`10240m`; hostname groups with no explicit limit now use `1m`. Other existing explicit
location directives remain unchanged. Raising a single business location's
limit does not require raising another Nginx limit on the forwarding ingress.
SafeLine and the application can impose their own limits; this setting does not
change how much of a request body SafeLine inspects.

## Shared server defaults

`nginx/params.conf` defines request/response buffering, cache policy, body-buffer
size, and proxy/client timeouts with ordinary `template_vars.get(...)` defaults.
A site without WAF uses it once; a site with WAF shares the same site defaults
between the forwarding ingress and the business origin. Override a shared
default through the existing template variables; keep path-specific native
directives inside business locations. A location override at the origin does not
change the forwarding ingress's timeout, buffering, or cache policy.

Custom templates must remove location-level includes of `nginx/params.conf`.
Otherwise their local defaults can override the hostname's merged settings,
and directives repeated within one location can fail nginx validation. This
changes coverage: locations that previously omitted the snippet now inherit
the shared defaults. Request headers and protocol-specific settings remain
location-local. The unused FastCGI temporary-file setting is removed; it does
not control HTTP proxy or gRPC traffic.

## Native nginx templates

A custom template owns the server's business directives and locations, not its
listeners, TLS, authentication endpoint or WAF forwarding. Context contains
`site`, `container`, `nginx`, `config`, and `template_vars`, plus `route_level_auth` (a boolean)
which indicates whether sharing a hostname requires location-level authentication. Read environment
values with `config.get("KEY")`. Undefined fields fail rendering.

Jinja names start with `local/` (the entry template's directory tree) or
`nginx/` (builtin templates). Business templates render once. Native nginx
`include` loads generated output and is distinct from a Jinja include. Data is
not rendered again; use Jinja comments to disable logic and raw blocks to emit
another template language.

```jinja
{% from "nginx/headers.j2" import proxy_headers with context %}
location / {
    {{ proxy_headers({"Host": "$host", "Authorization": "$http_authorization",
                      "X-Forwarded-For": None}) }}
    set $upstream "http://app:8080";
    proxy_pass $upstream;
}
```

`proxy_headers` and `grpc_headers` share one default header definition and emit
complete same-level sets. On shared hostnames with different authentication
requirements, use `route_authorization()` (also from `nginx/headers.j2`)
inside each native location, or write equivalent native nginx directives.
The authorization macro enables that route's declared authentication, or turns
it off for an unauthenticated route. A location without an explicit override
inherits the server's deny-by-default check. Native nginx validates directive
syntax; generated text is not searched for a particular directive spelling.
Explicit native `auth_request off` continues to override inherited protection
for intentional login endpoints; do not call `route_authorization()` there.
Override names are case-insensitive; values are native
nginx complex values, not directives or prequoted strings. `None` or `""` emits
an empty value so nginx suppresses that header. Adding a separate native
`proxy_set_header` in a child location stops nginx from inheriting the parent's
whole header set; call the macro in every location that needs customized headers.

`Host` and ordinary `Authorization` can be overridden as above. If a header is
explicitly configured in `Nginx.Auth.headers`, it is instead an authenticated credential:
its override is rejected to preserve the successful-authentication requirement.
`X-Auth-*` identity headers are reserved. The former `X-Proxy-Original-*`
headers are no longer used as metadata; application and auth locations still strip
the known fields and reject their explicit overrides. Original request values are `$original_scheme`, `$original_host`,
`$original_uri`, `$original_method`, `$original_client_ip`, and `$original_port`.

Generated output consists of `nginx.conf` and `sites/generated.conf`, containing
all effective hostname/listener groups and the fallback server when needed. Multiple declarations with the same
hostname, HTTP port and compatible HTTPS/WAF listener and WAF policy share one
server and contribute their distinct, once-rendered business locations. Literal
and wildcard hostnames are compared without case. Per-route authentication and
bypass settings may differ, using the explicit location authorization macro
above. Their declaration objects and per-declaration template variables remain
independent. Incompatible server policies are rejected; duplicate native
locations are rejected by `nginx -t`, never silently overwritten.
Read the root for shared request maps and the health listener; read a site file
for its maps, listeners, WAF path, authentication endpoint, and business locations.
Business templates are evaluated once and their text is embedded without another
Jinja pass. There are no generated per-site auth/business include directories.

For custom integrations migrating older generated names, replace `$cntr_*`
request references with the corresponding `$original_*` values above. The internal auth URI is
`/_internal/auth`, and reload acknowledgement uses `/run/nginx-health.sock`
with `/health`. Producer and consumer must use the same generated configuration;
there are no old-name aliases. CLI names are unchanged; URL-helper imports migrate as described above.

Custom `auth_request off`, `return`, rewrite and native location
selection retain nginx semantics. An early `return` is not protected by the
access phase. Preserve URI replacement and captures when migrating static
upstreams to Docker runtime DNS.

## Selection, publication and migration

### Nginx and SafeLine networks

SafeLine owns both bridges. The management bridge `safeline-ce` uses
`SAFELINE_SUBNET_PREFIX` (default `172.22.222`). All SafeLine services join it;
Nginx does not join it. Only SafeLine's management service additionally joins
the existing `nginx` network so the management UI proxy and SSO keep working.
The internal `safeline-origin` bridge uses `SAFELINE_ORIGIN_SUBNET_PREFIX`
(default `172.22.223`). Only Nginx (`.253`) and Tengine (`.254`) join it.
Choose a non-overlapping origin subnet before deployment. Nginx owns its
existing `nginx` network, not either SafeLine bridge. Dependency-only installations use the same
attachment rules.

For WAF-enabled sites the public Nginx listener sends ordinary requests to
Tengine's origin-network address at `.254:<NGINX_WAF_PORT>`. Set the SafeLine
site upstream to the fixed Nginx address on that same network, by default
`http://172.22.223.253:8000`. Nginx accepts TCP origin requests only from
Tengine's exact address on the business network. Application routing and
authentication run only at that origin. Explicit `Nginx.Waf.bypass` paths use a
private, site-specific Unix socket on the same origin server, preserving the
declared exception without exposing another TCP port or duplicating application
routes. An unavailable Tengine does not fall back to this socket.
Nginx applies client body limits where the business routes run. The WAF
ingress does not impose a second limit that could mask a location override;
SafeLine's own policies still apply.
Nginx replaces incoming `X-Forwarded-For` with the actual client address before
forwarding to SafeLine. SafeLine preserves Host and appends its incoming proxy
address with `$proxy_add_x_forwarded_for`. The TCP origin accepts only the exact
Tengine peer. Recursive realip trusts the two configured proxy addresses
(`.253` and `.254`), not the entire subnet. The private socket, when present,
accepts the forwarded address set by the local ingress. Host, URI and method come from the
native request and are snapshotted before business rewrites. The origin scheme
comes from the site's HTTPS setting: HTTPS sites redirect their public HTTP
listener rather than serving application traffic there.

No private metadata headers or client-identity gate are required for forwarding.
A probe routed through Tengine uses its actual connection source in the standard
forwarding chain. If a direct trusted-origin request has no usable forwarded
client address, nginx omits X-Real-IP and X-Forwarded-For instead of claiming the
proxy is the end user. Existing authentication and business policies still apply;
Authelia's native missing-XFF behavior uses its connection peer, so an ACL that
trusts the proxy network also applies to that case. This does not create or change
any ACL. A direct request from the management container is still outside the
Tengine-only origin boundary.

Pointing the origin at the public HTTP/HTTPS listener
instead would create a forwarding loop. The WAF port is not published to the
host. `SAFELINE_PORT=0` disables the optional management host port; its default
remains `9200` mapped to `1443`.

To keep an existing bridge on the previous default `172.22.242.0/24`, explicitly
set `SAFELINE_SUBNET_PREFIX=172.22.242` before applying the updated configuration.
Apply the updated Nginx and SafeLine configuration together. Manually change
existing `http://nginx:<NGINX_WAF_PORT>` site upstreams to the fixed business
address; stored SafeLine sites are not rewritten by LinkTools.
Changing `SAFELINE_SUBNET_PREFIX` separately remains a network migration, not a
partial service update. Check it against host/VPN/other Docker routes before
changing it. Scoped SafeLine removal does not remove a bridge still used by
Nginx; after uninstalling SafeLine, reapplying Nginx without WAF removes its old
attachment. The tool does not automatically tear down shared networks.

`dependencies` defines required installed dependencies and startup order
for an explicitly selected container. A different running service selected only
for configuration reconciliation follows its own Compose service dependencies,
without automatically starting the other dependencies of its owning container.
Runtime requirements follow declared container dependencies and native Compose
service edges; an nginx site declaration adds no global provider gate. Flare
navigation is optional and creates no startup dependency. Explicitly selecting
Flare still starts it.

## Operation lifecycle

Container declarations remain independent of execution. Prepared files, checks,
service recreation, recovery and ACME handling are specified in
[the lifecycle contract](lifecycle.md). There is no separate generated-config
or bootstrap interface on BaseContainer.

## Module path migration

Import extension declarations and URL factories from `linktools.cntr.ext`.
Downstream code using the former `linktools.cntr.integration` package must update
its imports; the former package is not retained as a compatibility alias.
Root imports of `Nginx`, `Flare`, and `Authelia` must also move to
`linktools.cntr.ext`; no compatibility aliases are provided. Generic container
and orchestration types, including `Integration` and `Integrations`, remain in
`linktools.cntr`. The `integrations` declaration property keeps its name;
its ordered declaration-composition shape is specified above.
