#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Single-pass template namespaces and complete proxy header ownership."""

from typing import TYPE_CHECKING

import pytest
from types import SimpleNamespace

from linktools.cntr import ContainerError
from linktools.cntr.ext import Nginx
from linktools.core import Config, ConfigSchema
from linktools.cntr.container import ContainerTemplateError


if TYPE_CHECKING:
    from typing import Any, Mapping, Optional
    from linktools.cntr import ContainerManager
    from linktools.cntr.container import BaseContainer
    from linktools.cntr.ext import ResolvedSite



def make_site(**kwargs):
    values = dict(server_name="app.example.test", https=True, waf=True, auth=True,
                  proxy="http://app:8080", auth_bypass=(), waf_bypass=(), default_server=False, template_vars={}, auth_headers={"Authorization": 'Bearer "$host"'})
    values.update(kwargs)
    site = SimpleNamespace(**values)
    site.key = "web"
    site.var_name = "s_test"
    return site


def prepared_config(nginx):
    """Render the immutable inputs consumed by the current Nginx lifecycle."""
    files, waf = nginx._rendered_site_files
    root = SimpleNamespace(template_vars={})
    rendered = nginx._render_site_template(
        nginx, nginx.get_source_path("templates", "nginx.conf"), root, has_waf_sites=waf, site_files=tuple(files))
    return dict(files, **{"nginx.conf": rendered})


def test_waf_forwarding_and_origin_trust_use_only_tengine_peer(fresh_manager):
    fresh_manager.config.set("SAFELINE_ORIGIN_SUBNET_PREFIX", "172.29.171")
    fresh_manager.config.set("NGINX_WAF_PORT", 8880)
    nginx = fresh_manager.containers["nginx"]
    rendered = nginx._render_site_template(nginx, nginx.get_source_path("templates", "server.conf"), make_site())
    assert 'proxy_pass http://172.29.171.254:8880;' in rendered
    assert 'set_real_ip_from 172.29.171.254;' in rendered
    assert 'if ($waf_origin_allowed = 0) { return 403; }' in rendered
    assert "set_real_ip_from 172.29.171.0/24" not in rendered


def test_header_macros_merge_case_insensitively_and_preserve_native_values(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "business.conf"
    source.write_text('''{% from "nginx/location.j2" import proxy_headers, grpc_headers with context %}
{{ proxy_headers({"host": "$native_host", "Origin": "https://$original_host/a\\\\b"}) }}
{{ grpc_headers({"Forwarded": "for=$original_client_ip"}) }}''')
    rendered = nginx._render_site_template(nginx, source, make_site())
    assert rendered.count('proxy_set_header "host" ') == 1
    assert 'proxy_set_header "Host" ' not in rendered
    assert 'proxy_set_header "host" "$native_host";' in rendered
    assert 'grpc_set_header "Forwarded" "for=$original_client_ip";' in rendered
    assert 'proxy_set_header "Connection" "$connection_upgrade";' in rendered
    assert 'proxy_set_header "Upgrade" "$http_upgrade";' in rendered
    assert 'grpc_set_header "Connection" "";' in rendered
    assert 'grpc_set_header "Upgrade" "";' in rendered
    for name in ("Scheme", "Host", "URI", "Method", "Client-IP"):
        assert 'proxy_set_header "X-Proxy-Original-' + name + '" "";' in rendered
    assert 'proxy_set_header "X-Forwarded-For" "$original_client_ip";' in rendered
    assert 'proxy_set_header "Forwarded" "";' in rendered


def test_grpc_headers_preserve_explicit_case_insensitive_overrides(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "grpc.conf"
    source.write_text('''{% from "nginx/location.j2" import grpc_headers with context %}
{{ grpc_headers({"connection": "$custom_connection", "upgrade": None}) }}''')
    rendered = nginx._render_site_template(nginx, source, make_site())
    assert 'grpc_set_header "connection" "$custom_connection";' in rendered
    assert 'grpc_set_header "upgrade" "";' in rendered
    assert 'grpc_set_header "Connection" ' not in rendered
    assert 'grpc_set_header "Upgrade" ' not in rendered


@pytest.mark.parametrize("overrides", [
    {"x-proxy-original-host": "bad"}, {"x-auth-user": "bad"}, {"authorization": "bad"},
    {"Host": "one", "host": "two"}, {"X-Test": "secret\nvalue"}, {"Bad\rName": "x"},
])
def test_header_overrides_reject_conflicts_and_controls(fresh_manager, overrides):
    with pytest.raises(ContainerError) as error:
        fresh_manager.containers["nginx"].header_items(make_site(), overrides)
    assert "secret" not in str(error.value)


def test_auth_maps_require_exact_success_without_regex_capture_side_effects(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    rendered = nginx._render_site_template(
        nginx, nginx.get_source_path("templates", "maps.conf"), make_site(auth_bypass=(r"^/public",)))
    gate = rendered[rendered.index('map "$auth_success_'):]
    assert '"1:0:1" 1;' in gate
    assert '"0:0:1" 1;' not in gate and '"1:1:1" 1;' not in gate
    assert "~" not in gate
    assert "default ${http_authorization};" in gate
    assert "${literal_dollar}host" in gate



def test_auth_status_regex_is_shared_and_only_bound_from_subrequests(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    source = nginx.get_source_path("templates", "nginx.conf")
    root = nginx._render_site_template(nginx, source, SimpleNamespace(template_vars={}), has_waf_sites=False)
    assert root.count("map $upstream_status $auth_response_success") == 1
    status_map = root.split("map $upstream_status $auth_response_success", 1)[1].split("}", 1)[0]
    assert "volatile;" in status_map
    assert "~^2[0-9][0-9]$ 1;" in status_map
    assert "(?<" not in status_map
    server = nginx._render_site_template(
        nginx, nginx.get_source_path("templates", "server.conf"), make_site())
    references = [line.strip() for line in server.splitlines() if "$auth_response_success" in line]
    assert references
    assert all(line.startswith("auth_request_set $auth_success_") for line in references)

def test_header_names_are_quoted_and_auth_data_is_not_reinterpreted(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    site = make_site(auth_headers={"#Odd": "{{not_jinja}} $value"})
    source = tmp_path / "business.conf"
    source.write_text('{% from "nginx/location.j2" import proxy_headers with context %}{{ proxy_headers() }}')
    assert 'proxy_set_header "#Odd" ' in nginx._render_site_template(nginx, source, site)
    maps = nginx._render_site_template(nginx, nginx.get_source_path("templates", "maps.conf"), site)
    assert "{{not_jinja}} ${literal_dollar}value" in maps


def test_namespaced_single_pass_includes_comments_raw_and_literal_values(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    (tmp_path / "headers.j2").write_text("local header body")
    (tmp_path / "child.conf").write_text("{{ template_vars.literal }}")
    source = tmp_path / "business.conf"
    source.write_text('''# {{ template_vars.comment }}
{% include "local/headers.j2" %}
{% include "local/child.conf" %}
{% from "nginx/location.j2" import proxy_headers with context %}{{ proxy_headers() }}
{% raw %}{{port}}{% endraw %}''')
    rendered = nginx._render_site_template(nginx, source, make_site(template_vars={
        "comment": "evaluated", "literal": "{{unexpanded}} $native",
    }))
    assert "# evaluated" in rendered
    assert "local header body" in rendered
    assert "{{unexpanded}} $native" in rendered
    assert "{{port}}" in rendered
    assert 'proxy_set_header "Host"' in rendered


@pytest.mark.parametrize("content", ["{{ missing }}", '{% include "child.conf" %}',
                                     '{% include "local/missing.conf" %}'])
def test_template_errors_identify_owner_and_entrypoint(fresh_manager, tmp_path, content):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "business.conf"
    source.write_text(content)
    with pytest.raises(ContainerTemplateError) as error:
        nginx._render_site_template(nginx, source, make_site())
    assert "for nginx:" in str(error.value)
    assert str(source) in str(error.value)


def test_business_file_is_rendered_once_for_repeated_preparation(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    calls = []
    source = tmp_path / "business.conf"
    source.write_text("{{ template_vars.record() }}\nlocation / { return 204; }")
    site = generation_site(nginx, server_name="_", default_server=True, https=True, waf=False, auth=False, template=source,
                     template_vars={"record": lambda: calls.append("render") or "# business"})
    nginx.__dict__["sites"] = {("nginx", "web"): site}
    owner = nginx
    first = prepared_config(nginx)
    second = prepared_config(nginx)
    assert calls == ["render"]
    assert set(first) == {"nginx.conf", "sites/generated.conf"}
    assert "include sites/" not in first["sites/generated.conf"]
    assert first["sites/generated.conf"] == second["sites/generated.conf"]
    assert 'return 200 "ready"' in first["nginx.conf"]
    assert first == second
    assert "/current/" not in "\n".join(first.values())
    assert "NGINX_ROOT_site" not in "\n".join(first.values())
    assert "default_server" in first["sites/generated.conf"]


@pytest.mark.parametrize("server_name", ["_", "app.example.test", "*.example.test", "~^app\\.example\\.test$"])
@pytest.mark.parametrize("default", [False, True])
def test_default_listeners_are_explicit_and_independent_of_server_name(
        fresh_manager: "ContainerManager", server_name: str, default: bool) -> None:
    nginx = fresh_manager.containers["nginx"]
    site = make_site(server_name=server_name, default_server=default)
    rendered = nginx._render_site_template(
        nginx, nginx.get_source_path("templates", "server.conf"), site)
    assert rendered.count("default_server") == (3 if default else 0)
    assert rendered.count("server_name " + server_name + ";") == 3
    assert "auth_request /_internal/auth;" in rendered
    assert "proxy_pass http://172.22.223.254:8000;" in rendered
    assert "ssl_certificate " in rendered


def generation_site(nginx: "BaseContainer", key: str = "web",
                    ports: "Optional[Mapping[str, int]]" = None, **kwargs: "Any") -> "ResolvedSite":
    from types import SimpleNamespace
    from linktools.cntr.ext import ResolvedSite

    def get_config(key: str, **options: "Any") -> "Any":
        return ports[key] if ports and key in ports else nginx.get_config(key, **options)

    config = Config(None, ConfigSchema(), [])
    config.get = get_config
    producer = SimpleNamespace(name=key, manager=nginx.manager,
                               get_config=get_config, config=config)
    values = dict(server_name="app.example.test", proxy="http://app:8080",
                  https=False, waf=False, auth=False)
    values.update(kwargs)
    positions = nginx.__dict__.setdefault("_test_site_positions", [])
    positions.append(key)
    return ResolvedSite(producer, Nginx.site(**values), len(positions) - 1)


@pytest.mark.parametrize("default", [False, True])
def test_fallback_depends_on_explicit_default_not_underscore(fresh_manager: "ContainerManager", default: bool) -> None:
    nginx = fresh_manager.containers["nginx"]
    site = generation_site(nginx, server_name="_", default_server=default)
    nginx.__dict__["sites"] = {site._declaration: site}
    files = prepared_config(nginx)
    rendered = files["sites/generated.conf"]
    assert ('server_name "";' in rendered) is not default
    assert "default_server" in rendered
    assert "server_name _;" in rendered
    business = rendered.split('server_name "";', 1)[0]
    if not default:
        business = business.rsplit("server {", 1)[0]
    assert ("default_server" in business) is default


def test_disabled_default_keeps_fallback_without_resolving_other_fields(fresh_manager: "ContainerManager") -> None:
    from linktools.runtime import lazy_load

    def fail() -> None:
        raise AssertionError("disabled site evaluated")

    nginx = fresh_manager.containers["nginx"]
    site = generation_site(nginx, server_name="", default_server=lazy_load(fail), proxy=lazy_load(fail))
    nginx.__dict__["sites"] = {site._declaration: site}
    files = prepared_config(nginx)
    assert 'server_name "";' in files["sites/generated.conf"]
    assert "server_name app.example.test;" not in files["sites/generated.conf"]


@pytest.mark.parametrize("shared", [True, False])
def test_explicit_defaults_only_conflict_on_shared_listeners(fresh_manager: "ContainerManager", shared: bool) -> None:
    nginx = fresh_manager.containers["nginx"]
    first = generation_site(nginx, "first", ports={"NGINX_HTTP_PORT": 8080}, default_server=True)
    second = generation_site(nginx, "second", ports={"NGINX_HTTP_PORT": 8080 if shared else 8081}, default_server=True)
    nginx.__dict__["sites"] = {site._declaration: site for site in (first, second)}
    owner = nginx
    if shared:
        with pytest.raises(ContainerError, match="[Dd]efault"):
            prepared_config(nginx)
    else:
        files = prepared_config(nginx)
        assert "listen 8080 default_server;" in files["sites/generated.conf"]
        assert "listen 8081 default_server;" in files["sites/generated.conf"]
        assert 'server_name "";' not in files["sites/generated.conf"]


@pytest.mark.parametrize("capability,port", [("https", "NGINX_HTTPS_PORT"), ("waf", "NGINX_WAF_PORT")])
def test_defaults_detect_collisions_on_optional_listeners(
        fresh_manager: "ContainerManager", capability: str, port: str) -> None:
    nginx = fresh_manager.containers["nginx"]
    first = generation_site(nginx, "first", ports={"NGINX_HTTP_PORT": 8080, port: 8443},
                            default_server=True, **{capability: True})
    second = generation_site(nginx, "second", ports={"NGINX_HTTP_PORT": 8081, port: 8443},
                             default_server=True, **{capability: True})
    nginx.__dict__["sites"] = {site._declaration: site for site in (first, second)}
    with pytest.raises(ContainerError, match="[Dd]efault"):
        prepared_config(nginx)


def test_shared_hostname_routes_merge_with_independent_auth_maps(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    api_template = tmp_path / "api.conf"
    web_template = tmp_path / "web.conf"
    api_template.write_text("location /api { return 204; }")
    web_template.write_text("location /web { return 204; }")
    api = generation_site(nginx, "api", template=api_template, https=True,
                          auth=Nginx.Auth(enabled=True, bypass=(r"^/public/",)))
    web = generation_site(nginx, "web", template=web_template, https=True,
                          auth=Nginx.Auth(enabled=True, bypass=(r"^/public/",)))
    nginx.__dict__["sites"] = {site._declaration: site for site in (api, web)}
    files = prepared_config(nginx)
    servers = [value for name, value in files.items() if name.startswith("sites/")]
    assert len(servers) == 1
    server = servers[0]
    assert server.count("server_name app.example.test;") == 2
    assert "location /api { return 204; }" in server
    assert "location /web { return 204; }" in server
    for site in (api, web):
        assert "# site {}".format(site.producer.name) in server
        assert "$auth_verified_" + site.var_name in server
        assert "auth_request_set $auth_success_" + site.var_name in server


def test_site_auth_headers_validated_once_for_maps_and_locations(fresh_manager, tmp_path, monkeypatch):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "site.conf"
    source.write_text(
        '{% from "nginx/location.j2" import proxy_headers, grpc_headers with context %}'
        'location /http { {{ proxy_headers() }} proxy_pass http://app:8080; }'
        'location /grpc { {{ grpc_headers() }} grpc_pass grpc://app:8081; }')
    site = generation_site(nginx, template=source, https=True,
                           auth=Nginx.Auth(enabled=True, headers={"Z-Role": "trusted", "Authorization": "Bearer token"}))
    nginx.__dict__["sites"] = {site._declaration: site}
    validate = nginx.validated_auth_headers
    calls = []

    def counted(headers):
        calls.append(tuple(headers))
        return validate(headers)

    monkeypatch.setattr(nginx, "validated_auth_headers", counted)
    files = prepared_config(nginx)
    server = files["sites/generated.conf"]
    assert calls == [("Z-Role", "Authorization")]
    assert tuple(site.auth_headers) == ("Authorization", "Z-Role")
    for directive in ("proxy_set_header", "grpc_set_header"):
        assert f'{directive} "Authorization" "$credential_{site.var_name}_0";' in server
        assert f'{directive} "Z-Role" "$credential_{site.var_name}_1";' in server
    assert f'map $auth_verified_{site.var_name} $credential_{site.var_name}_0' in server
    assert 'default ${http_authorization};' in server
    assert '1 "Bearer token";' in server
    assert 'default ${http_z_role};' in server
    assert '1 "trusted";' in server


@pytest.mark.parametrize("headers", [
    {"X-Auth-User": "bad"}, {"X-Proxy-Original-Host": "bad"},
    {"My-Key": "x", "my-key": "y"}, {"Bad\nKey": "x"},
])
def test_site_auth_header_validation_rejects_invalid_declarations(fresh_manager, headers):
    nginx = fresh_manager.containers["nginx"]
    site = generation_site(nginx, https=True, auth=Nginx.Auth(enabled=True, headers=headers))
    with pytest.raises(ContainerError):
        site.resolve()


def test_shared_hostname_preserves_independent_auth_and_bypass(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    public_template = tmp_path / "public.conf"
    protected_template = tmp_path / "protected.conf"
    public_template.write_text(
        '{% from "nginx/location.j2" import proxy_headers, route_auth with context %}'
        'location /public { {{ route_auth() }} {{ proxy_headers() }} '
        'proxy_pass http://public:8080; }')
    protected_template.write_text(
        '{% from "nginx/location.j2" import proxy_headers, route_auth with context %}'
        'location /admin { {{ route_auth() }} {{ proxy_headers() }} '
        'proxy_pass http://protected:8080; }')
    public = generation_site(nginx, "public", template=public_template, https=True, auth=False)
    protected = generation_site(
        nginx, "protected", template=protected_template, https=True,
        auth=Nginx.Auth(enabled=True, bypass=(r"^/admin/free",)))
    nginx.__dict__["sites"] = {site._declaration: site for site in (public, protected)}
    files = prepared_config(nginx)
    shared = files["sites/generated.conf"]
    assert len([name for name in files if name.startswith("sites/")]) == 1
    assert "auth_request /_internal/auth-deny;" in shared
    assert "auth_request /_internal/auth/" + protected.var_name + ";" in shared
    assert "location = /_internal/auth/" + protected.var_name in shared
    assert "auth_request off;" in shared
    assert "$auth_skip_" + protected.var_name in shared
    assert "location /public {" in shared and "location /admin {" in shared


def test_shared_hostname_inherits_deny_for_custom_auth_without_override(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "custom.conf"
    source.write_text("location /admin { proxy_pass http://app; }")
    public = generation_site(nginx, "public", https=True, auth=False)
    protected = generation_site(nginx, "admin", https=True, auth=True, template=source)
    nginx.__dict__["sites"] = {site._declaration: site for site in (public, protected)}
    files = prepared_config(nginx)
    server = files["sites/generated.conf"]
    assert "auth_request /_internal/auth-deny;" in server
    assert "location /admin { proxy_pass http://app; }" in server


def test_shared_hostname_accepts_equivalent_quoted_native_auth(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "quoted.conf"
    public = generation_site(nginx, "public", https=True, auth=False)
    protected = generation_site(nginx, "admin", https=True, auth=True, template=source)
    path = "/_internal/auth/" + protected.var_name
    source.write_text('location /admin { auth_request "' + path + '"; proxy_pass http://app; }')
    nginx.__dict__["sites"] = {site._declaration: site for site in (public, protected)}
    files = prepared_config(nginx)
    server = files["sites/generated.conf"]
    assert 'auth_request "' + path + '";' in server
    assert "location = " + path in server


def test_shared_hostname_rejects_incompatible_waf_policies(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    api = generation_site(nginx, "api", waf=Nginx.Waf(enabled=True, bypass=(r"^/api/public/",)))
    web = generation_site(nginx, "web", waf=Nginx.Waf(enabled=True, bypass=(r"^/web/public/",)))
    nginx.__dict__["sites"] = {site._declaration: site for site in (api, web)}
    with pytest.raises(ContainerError, match="Incompatible nginx routing policies"):
        prepared_config(nginx)


def test_shared_hostname_normalizes_literal_case(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    api_template = tmp_path / "api.conf"
    web_template = tmp_path / "web.conf"
    api_template.write_text("location /api { return 204; }")
    web_template.write_text("location /web { return 204; }")
    api = generation_site(nginx, "api", server_name="App.Example.Test", template=api_template)
    web = generation_site(nginx, "web", server_name="app.example.test", template=web_template)
    nginx.__dict__["sites"] = {site._declaration: site for site in (api, web)}
    files = prepared_config(nginx)
    shared = [contents for name, contents in files.items()
              if name.startswith("sites/")]
    assert len(shared) == 1
    assert "location /api {" in shared[0] and "location /web {" in shared[0]
    assert shared[0].lower().count("server_name app.example.test;") == 1


def test_duplicate_locations_remain_visible_to_native_validator(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    first = generation_site(nginx, "first")
    second = generation_site(nginx, "second")
    nginx.__dict__["sites"] = {site._declaration: site for site in (first, second)}
    files = prepared_config(nginx)
    combined = files["sites/generated.conf"]
    assert combined.split('server_name "";', 1)[0].count("location / {") == 2


def test_header_overrides_suppress_headers_without_losing_same_level_defaults(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    headers = dict(nginx.header_items(make_site(auth_headers={}), {
        "host": "$host", "Authorization": "$http_authorization", "X-Forwarded-For": None,
    }))
    assert headers["host"] == '"$host"'
    assert headers["Authorization"] == '"$http_authorization"'
    assert headers["X-Forwarded-For"] == '""'
    assert headers["X-Real-IP"] == '"$original_client_ip"'
    assert headers["X-Proxy-Original-Host"] == '""'
    assert "Host" not in headers


def test_generated_sites_are_self_contained_and_internal_names_are_purpose_specific(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    site = generation_site(nginx, default_server=True, https=True, waf=True, auth=True)
    nginx.__dict__["sites"] = {("nginx", "web"): site}
    files = prepared_config(nginx)
    assert set(files) == {"nginx.conf", "sites/generated.conf"}
    rendered = files["sites/generated.conf"]
    assert "location = /_internal/auth" in rendered
    assert "location / {" in rendered
    assert "include sites/" not in rendered
    assert "include /etc/nginx/managed/sites/generated.conf;" in files["nginx.conf"]
    assert all("cntr" not in text for text in files.values())
    assert "map $server_port $original_uri" in files["nginx.conf"]
    assert "map $server_port $request_uri" not in files["nginx.conf"]


def test_embedded_business_preserves_multiline_quoted_values(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "business.conf"
    content = 'location / { return 200 "first\nsecond"; }'
    source.write_text(content)
    site = generation_site(nginx, default_server=True, https=True, auth=False, waf=False, template=source)
    nginx.__dict__["sites"] = {("nginx", "web"): site}
    rendered = prepared_config(nginx)["sites/generated.conf"]
    assert content in rendered


def test_original_field_definition_drives_native_values_and_snapshot(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    nginx.original_fields = tuple(
        (name, "$custom_host" if name == "host" else expression, origin)
        for name, expression, origin in nginx.original_fields
    )
    root = nginx._render_site_template(
        nginx, nginx.get_source_path("templates", "nginx.conf"),
        SimpleNamespace(template_vars={}), has_waf_sites=True)
    assert "map $server_port $original_host {\n        default $custom_host;" in root
    assert "$http_x_proxy_original_" not in root
    assert "$waf_origin_valid" not in root
    for https in (False, True):
        server = nginx._render_site_template(
            nginx, nginx.get_source_path("templates", "server.conf"), make_site(waf=True, https=https))
        assert "real_ip_header X-Forwarded-For;" in server
        assert "real_ip_recursive on;" in server
        assert "set $waf_scheme " + ("https" if https else "http") + ";" in server
        assert "$original_host|$original_uri|$original_method|" in server
        waf_location = server.split("location / {", 1)[1].split("}", 1)[0]
        assert "X-Proxy-Original-" not in waf_location


def test_identity_field_definition_drives_capture_output_and_protection(fresh_manager, monkeypatch):
    nginx = fresh_manager.containers["nginx"]
    monkeypatch.setattr(type(nginx), "identity_headers", ("User", "Groups", "Name", "Display"))
    site = make_site()
    for source in ("server.conf", "maps.conf", "default.conf"):
        rendered = nginx._render_site_template(
            nginx, nginx.get_source_path("templates", source), site, route_level_auth=True)
        assert "email" not in rendered.lower()
        assert "display" in rendered.lower()
    headers = dict(nginx.header_items(site))
    assert headers["X-Auth-Display"].startswith('\"$identity_')
    assert "X-Auth-Email" not in headers
    with pytest.raises(ContainerError, match="reserved"):
        nginx.validated_auth_headers({"X-Auth-Display": "forged"})
    with pytest.raises(ContainerError, match="reserved"):
        nginx.header_items(site, {"X-Auth-Display": "forged"})


def test_request_header_definition_drives_business_auth_and_waf(fresh_manager, monkeypatch):
    nginx = fresh_manager.containers["nginx"]
    monkeypatch.setattr(type(nginx), "request_headers", tuple(
        (name, "$custom_host" if name == "Host" else value)
        for name, value in nginx.request_headers
    ))
    site = make_site(waf=True)
    for kind in ("proxy", "grpc", "auth"):
        headers = dict(nginx.header_items(site, kind=kind))
        assert headers["Host"] == '\"$custom_host\"'
        assert headers["X-Forwarded-For"] == '\"$original_client_ip\"'
        assert headers["Forwarded"] == '\"\"'
    server = nginx._render_site_template(
        nginx, nginx.get_source_path("templates", "server.conf"), site)
    assert "proxy_set_header Host $custom_host;" in server
    assert "proxy_set_header Host $original_host;" not in server
    headers = dict(nginx.header_items(site, {"hOsT": "backend.example", "x-forwarded-port": ""}))
    assert headers["hOsT"] == '\"backend.example\"'
    assert headers["x-forwarded-port"] == '\"\"'
    with pytest.raises(ContainerError, match="reserved"):
        nginx.validated_auth_headers({"x-forwarded-for": "forged"})


@pytest.mark.parametrize("https", [False, True])
@pytest.mark.parametrize("waf", [False, True])
@pytest.mark.parametrize("limit", [None, "10m", 0])
def test_site_body_limit_applies_only_where_business_routes_run(fresh_manager, https, waf, limit):
    nginx = fresh_manager.containers["nginx"]
    site = generation_site(nginx, https=https, waf=waf, default_server=True,
                           template_vars={} if limit is None else {"client_max_body_size": limit})
    nginx.__dict__["sites"] = {site._declaration: site}
    rendered = prepared_config(nginx)["sites/generated.conf"]
    value = "1m" if limit is None else str(limit)
    assert rendered.count('client_max_body_size "' + value + '";') == 1
    assert rendered.count("client_max_body_size 0;") == int(waf)


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("waf", [False, True])
@pytest.mark.parametrize("left,right,compatible", [
    ({}, {"client_max_body_size": "10m"}, True),
    ({"client_max_body_size": "1m"}, {"client_max_body_size": "10m"}, False),
    ({"client_max_body_size": 0}, {"client_max_body_size": 0}, True),
    ({"client_max_body_size": 0}, {"client_max_body_size": "0"}, False),
    ({"custom": {"nested": [1, 2]}}, {"custom": {"nested": [1, 2]}}, True),
    ({"custom": [1]}, {"custom": [2]}, False),
    ({"first": "kept"}, {"second": "kept"}, True),
])
def test_shared_hostname_merges_explicit_template_variables(
        fresh_manager, tmp_path, left, right, compatible, reverse, waf):
    nginx = fresh_manager.containers["nginx"]
    from copy import deepcopy
    declarations = [left, right]
    original = deepcopy(declarations)
    sites = []
    for index, values in enumerate(declarations):
        path = tmp_path / (str(index) + ".conf")
        path.write_text("# local " + str(index) + " {{ template_vars | length }}\nlocation /route" + str(index) + " { return 204; }")
        sites.append(generation_site(nginx, str(index), template=path, template_vars=values, waf=waf, default_server=index == 0))
    if reverse:
        sites.reverse()
    nginx.__dict__["sites"] = {site._declaration: site for site in sites}
    if compatible:
        rendered = prepared_config(nginx)["sites/generated.conf"]
        assert "# local 0 " + str(len(left)) in rendered
        assert "# local 1 " + str(len(right)) in rendered
        value = right.get("client_max_body_size", left.get("client_max_body_size", "1m"))
        assert rendered.count('client_max_body_size "' + str(value) + '";') == 1
    else:
        with pytest.raises(ContainerError, match="Conflicting nginx template variable"):
            prepared_config(nginx)
    assert declarations == original
    for site in sites:
        assert dict(site.template_vars) == dict(site._declaration.template_vars)


def test_template_variable_conflict_does_not_disclose_values(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    sites = [generation_site(nginx, str(index), template_vars={"secret": value})
             for index, value in enumerate(("private-one", "private-two"))]
    nginx.__dict__["sites"] = {site._declaration: site for site in sites}
    with pytest.raises(ContainerError) as error:
        prepared_config(nginx)
    assert "secret" in str(error.value)
    assert "nginx" in str(error.value)
    assert "private-one" not in str(error.value)
    assert "private-two" not in str(error.value)


def test_native_location_body_limit_can_override_site_default(fresh_manager, tmp_path):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "upload.conf"
    source.write_text("location / { client_max_body_size 0; return 204; }")
    site = generation_site(nginx, template=source, waf=True,
                           template_vars={"client_max_body_size": "10m"})
    nginx.__dict__["sites"] = {site._declaration: site}
    rendered = prepared_config(nginx)["sites/generated.conf"]
    assert rendered.count('client_max_body_size "10m";') == 1
    assert rendered.count("client_max_body_size 0;") == 2


def test_body_limit_is_one_quoted_token_and_rejects_control_characters(fresh_manager):
    nginx = fresh_manager.containers["nginx"]
    source = nginx.get_source_path("templates", "server.conf")
    rendered = nginx._render_site_template(nginx, source,
        make_site(template_vars={"client_max_body_size": '10m; include /other;'}))
    assert 'client_max_body_size "10m; include /other;";' in rendered
    with pytest.raises(ContainerError, match="control character"):
        nginx._render_site_template(nginx, source,
            make_site(template_vars={"client_max_body_size": "10m;\ninclude /other;"}))


@pytest.mark.parametrize("values", [{}, {"client_max_body_size": "10m"},
                                   {"client_max_body_size": 0}, {"client_max_body_size": None},
                                   {"business_value": "kept"}])
def test_body_limit_does_not_inject_or_change_template_variables(fresh_manager, values):
    nginx = fresh_manager.containers["nginx"]
    site = generation_site(nginx, template_vars=values)
    assert dict(site.template_vars) == values
    assert dict(site._declaration.template_vars) == values


@pytest.mark.parametrize("waf", [False, True])
def test_server_parameters_have_shared_defaults_and_explicit_overrides(fresh_manager, tmp_path, waf):
    nginx = fresh_manager.containers["nginx"]
    source = tmp_path / "custom.conf"
    source.write_text("location / { proxy_read_timeout 7s; return 204; }")
    values = {"proxy_request_buffering": "on", "proxy_buffering": "on",
              "client_body_buffer_size": "4k", "proxy_connect_timeout": "11s",
              "proxy_read_timeout": "12s", "proxy_send_timeout": "13s", "send_timeout": "14s"}
    site = generation_site(nginx, template=source, template_vars=values, waf=waf, default_server=True)
    nginx.__dict__["sites"] = {site._declaration: site}
    rendered = prepared_config(nginx)["sites/generated.conf"]
    for key, value in dict(values, proxy_cache="off").items():
        assert rendered.count(key + ' "' + value + '";') == 1 + int(waf)
    assert rendered.count("proxy_read_timeout 7s;") == 1
    assert "fastcgi_max_temp_file_size" not in rendered
    assert dict(site.template_vars) == values
