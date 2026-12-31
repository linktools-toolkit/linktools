# linktools-cntr

Docker 容器部署和管理工具，为 homelab 及服务器环境提供统一的容器生命周期管理（命令前缀 `ct-cntr`）。

### 指定容器的操作范围

`ct-cntr up --pull safeline sublink omniroute` 只刷新和构建这三个容器自身的服务，不自动拉取或构建 nginx、Authelia 等依赖。关联且正在运行的集成消费者会生成候选配置，仅生成挂载变化时随本次 up 重建；其已应用镜像和其他配置保持不变。未运行消费者不自动启动。已有依赖只做就绪检查；缺少必要依赖时会在镜像操作和停止容器之前提示，把需要的容器显式加到命令中即可。`restart` 和 `exec <容器> up/restart` 遵循相同边界。

`ct-cntr up --pull --prune [容器名…]` 在部署成功后运行 [`docker system prune --force`](https://docs.docker.com/reference/cli/docker/system/prune/)，不再提示确认，不加 `-a` 或 `--volumes`。清理范围是整个 Docker daemon，可能清掉其他项目的已停止容器、未使用的网络、悬空镜像及构建缓存，不限于指定容器。`--dry-run` 只提示，不执行。

未指定容器的 `ct-cntr up` 仍处理完整项目。依赖关系不会从 Compose 模型删除；若共享服务作者、运行中的重启依赖或 namespace 绑定必须联合操作，会明确要求共同选择，不能静默扩大范围。

## 开始使用

以基于 Debian 的系统为例，先安装运行环境：

```bash
# 安装 Python3、Git、Docker、Docker Compose
wget -qO- get.docker.com | bash
sudo apt-get update
sudo apt-get install -y python3 python3-pip git docker-compose-plugin
```

安装 linktools-cntr：

```bash
python3 -m pip install -U linktools linktools-cntr

# 安装 GitHub 最新开发版
python3 -m pip install --ignore-installed \
  "linktools@ git+https://github.com/linktools-toolkit/linktools.git@master#subdirectory=linktools" \
  "linktools-cntr@ git+https://github.com/linktools-toolkit/linktools.git@master#subdirectory=linktools-cntr"
```

## 容器部署示例

### All in one 环境

PVE、OpenWRT、飞牛 OS、WAF、SSO、导航页等等

👉 [搭建文档](https://github.com/linktools-toolkit/linktools-homelab/blob/master/2xx-homelab/221-fnos/README.md)

### Xray Server

gRPC + SSL + VLESS

👉 [搭建文档](https://github.com/linktools-toolkit/linktools-homelab/blob/master/3xx-proxy/320-xray-server/README.md)

### Redroid

Docker 版 Android 容器，以及编译环境

👉 [搭建文档](https://github.com/linktools-toolkit/linktools-homelab/blob/master/4xx-mobile/400-redroid/README.md)

## 内置容器

linktools-cntr 内置了常用容器定义，开箱即用：

| 容器 | 说明 |
|------|------|
| nginx | 反向代理（含 ACME 自动证书） |
| lldap | 轻量级 LDAP 目录服务 |
| authelia | 单点登录 / 双因素认证 |
| safeline | Web 应用防火墙 |
| portainer | 容器可视化管理界面 |

更多容器可通过添加外部仓库获取（参见下方仓库管理命令）。

## 内置配置项

首次部署时会引导填写配置项，内置的全局配置参数包括：

| 参数 | 类型 | 默认值 | 描述 |
|------|------|--------|------|
| `CONTAINER_TYPE` | str | — | 容器运行时：`docker` / `docker-rootless` |
| `DOCKER_USER` | str | 当前用户 | 部分 rootless 容器使用此用户权限运行 |
| `DOCKER_HOST` | str | `/var/run/docker.sock` | Docker Daemon 地址 |
| `DOCKER_APP_PATH` | str | `~/.linktools/data/container/app` | 容器数据持久化目录（建议置于 SSD） |
| `DOCKER_APP_DATA_PATH` | str | 默认同`DOCKER_APP_PATH` | 不频繁读写的持久化目录（可置于 HDD） |
| `CNTR_HOST` | str | 当前局域网 IP | 宿主机 IP 地址 |

## 常用命令

```bash
# 查看帮助（每个子命令均支持 -h 参数）
ct-cntr -h

#######################
# 仓库管理（支持 git 链接和本地路径）
#######################

# 添加容器仓库
ct-cntr repo add https://github.com/linktools-toolkit/linktools-homelab

# 拉取仓库最新代码
ct-cntr repo update

# 删除仓库
ct-cntr repo remove

#######################
# 容器安装列表管理
#######################

# 添加要部署的容器
ct-cntr add nginx lldap authelia portainer

# 从部署列表移除容器
ct-cntr remove nginx

#######################
# 容器生命周期管理
#######################

# 启动容器
ct-cntr up

# 重启容器
ct-cntr restart

# 停止容器
ct-cntr down

#######################
# 配置管理
#######################

# 查看 linktools-cntr 自身配置的帮助（Docker Compose 配置见下方 ct-cntr compose）
ct-cntr config

# 列出所有配置变量
ct-cntr config list

# 设置配置变量
ct-cntr config set NGINX_ROOT_DOMAIN=example.com ACME_DNS_API=dns_ali Ali_Key=xxx Ali_Secret=yyy

# 指定 ACME CA 与账户邮箱（默认 CA 为 Let's Encrypt，邮箱可选）
ct-cntr config set ACME_SERVER=letsencrypt ACME_ACCOUNT_EMAIL=admin@example.com

# 删除配置变量
ct-cntr config unset NGINX_ROOT_DOMAIN ACME_DNS_API Ali_Key Ali_Secret

# 使用编辑器直接编辑配置文件
ct-cntr config edit --editor vim

# 重新加载配置
ct-cntr config reload
```

nginx 的 ACME 证书在镜像**构建期**签发。nginx 使用固定镜像名；证书域名、CA 或 DNS 凭据摘要等原生构建参数变化时，框架根据构建摘要在部署前构建镜像；容器启动前只离线校验证书、导入镜像中已签发的证书与 ACME 状态，不进行网络签发。只有实际域名和 ACME 设置匹配且证书有效时才继续复用；切换证书通过 `certs/versions` 与 `certs/live` 原子切换，原有证书和账号数据不会直接覆盖。自动续期仍在容器运行期间按照 cron 执行；证书域名或 CA 更新将触发新镜像构建。镜像构建会显式重新签发证书，因此反复强制重建可能触发 CA 频率限制。`--pull` 只请求更新基础镜像，不保证跳过 Docker 构建缓存或重新签发证书。

DNS 凭据通过 BuildKit secret 和运行时只读挂载传入，不作为明文构建参数。acme.sh 可能将凭据保存在 ACME 状态中；该状态为账号复用和续期完整保留，因此自用镜像、持久化目录及账号备份可能包含当前或旧 DNS 凭据，以及证书和账号私钥，请保持私有。

## 进阶功能

```bash
#######################
# 输出最终解析后的 Docker Compose 模型（只读；不涉及生命周期）
#######################

ct-cntr compose                        # 完整已安装项目
ct-cntr compose nginx --format json    # 只筛选 nginx 对应的 service
ct-cntr compose --check                # 只校验，不输出内容

#######################
# 实际运行状态（只读；如需要 sudo 密码会阻塞等待输入）
#######################

ct-cntr status
ct-cntr status --json

#######################
# 执行计划（只展示会发生什么，不实际执行）
#######################

ct-cntr up --dry-run
ct-cntr restart --dry-run
ct-cntr down --dry-run

#######################
# 诊断（只读；--json 输出结构化结果供 CI 使用）
#######################

ct-cntr doctor --json
ct-cntr doctor --check        # 存在 WARN 级别 finding 时非零退出
ct-cntr doctor --runtime      # 额外对实际 docker/compose 运行时校验 compose config
```

### 本地文件配置（`.linktools.json`）

`.linktools.json`/`linktools.json` 是通用的项目清单（project profile，`linktools.core.ProjectProfile` 负责读取与合并），不是 cntr 专属格式，也不是独立的配置系统——它只是接入现有 ConfigResolver 的两个轻量文件层：用户级 `~/.linktools/linktools.json` 与本地级 `<root>/.linktools.json`。不要求 `version`/`kind`/`schema_version`/`components`。容器仓库可以在根目录放置本地文件，声明该仓库对 `linktools-cntr` 的版本要求（`requires`），以及仓库内容器的本地默认环境值（`env`）。缺失该文件的仓库正常可用。

```json
{
  "requires": {
    "linktools-cntr": ">=0.10.0,<1.0"
  },
  "env": {
    "STORAGE_PATH": "./storage"
  }
}
```

cntr 只读取仓库自己本地文件里的 `requires.linktools-cntr`——用户级文件、`ct-cntr config set` 持久化值、运行时覆盖都不能放宽或覆盖仓库自身声明的兼容性要求。不满足（或 specifier 非法）时，`repo add`/`repo update`/加载都会在该仓库的 `container.py` 被导入前拒绝；`requires` 中的其他 key（如 `linktools-ai`）cntr 完全忽略。

### Compose 渲染 Hook

容器发现由内部 Loader 完成；访问 `manager.containers` 时会自动通过生命周期执行一次所有容器的 `on_init()`。容器内部的 `self.containers` 直接引用已构造的完整注册表，因此在 `on_init()` 中访问不会递归，但不应依赖其他容器的 `on_init()` 已经完成。初始化期间不应通过 `self.manager.containers` 间接重新进入初始化；任一 `on_init()` 失败将终止本次初始化。

在容器的 `on_init()` 中通过 `self.hooks.register(HookPhase.BEFORE_COMPOSE_RENDER, ...)` 或 `self.hooks.register(HookPhase.AFTER_COMPOSE_RENDER, ...)` 注册 Hook，按 `order`、依赖关系和注册顺序执行。两者成对括住同一次渲染：`BEFORE_COMPOSE_RENDER` 在模板渲染之前执行，不接收数据，可先调整模板会解析到的容器状态；`AFTER_COMPOSE_RENDER` 在模板解析及服务、网络默认值补全之后执行，接收渲染后的 Compose 字典，可原地修改。同一准备阶段只在首次渲染时执行；进入新的执行准备阶段会重置框架生成的 Compose、Dockerfile 和服务缓存，保留显式赋值的覆盖。没有 Compose 模板时不执行。

```python
from typing import TYPE_CHECKING
from linktools.cntr import BaseContainer
from linktools.cntr.lifecycle import HookPhase

if TYPE_CHECKING:
    from typing import Any

class Container(BaseContainer):
    def on_init(self) -> None:
        self.hooks.register(
            HookPhase.AFTER_COMPOSE_RENDER,
            self._add_compose_labels,
            key="compose-labels",
        )

    def _add_compose_labels(self, compose: "dict[str, Any]") -> None:
        compose["services"]["app"].setdefault("labels", {})["example.enabled"] = "true"
```

修改会体现在后续缓存、Compose 文件和执行计划中。`ct-cntr doctor`、执行计划等只读操作也可能触发渲染，因此这两个 Hook 只应调整内存中的状态或字典，不应写文件或执行其他外部操作。

```bash
ct-cntr repo status
ct-cntr repo validate --json
ct-cntr repo update --json   # 每个仓库都会更新并重新校验；任意仓库更新失败或不兼容都会让命令非零退出
```

## 容器操作时序

共享上下文为 `OperationContext`。`on_starting` 负责显式目标的持久初始化，已有 `BEFORE_START` hook 写入生成文件，`on_check` 验证；实际应用与失败恢复统一由框架负责。

`up`：确定范围 → 显式目标初始化 → 比较关联运行消费者的实际生成文件挂载 → 实际目标启动 hook → 准备显式镜像 → 检查 → Compose 应用、确认就绪并记录成功快照 → 启动后 hook。`restart` 全部准备和检查通过后才停止显式目标。

生成配置的容器可按需定义自己的 `config_path` cached property，调用 `self.prepare_files(files)` 返回内容 hash 目录。它在同一集成快照内固定内容和路径，只注册已有启动 hook，不立即写文件；Compose 模板直接引用该真实路径。框架不要求或扫描这个属性，也不需要额外集成回调或配置 revision getter。

调用方有独立版本时可用 `self.prepare_files(files, revision="release-2026-10-17")`。显式 revision 由调用方管理，不混入内容摘要；框架将字符串编码到独立目录命名空间，文件内容或名称变化须同步换版本。mode 仅用于初次创建；复用时不校验或重置现存权限及归属，仍校验字节内容、目录结构和软链接。同次声明或现存目录发生版本冲突时拒绝，不覆盖旧代。版本在声明时捕获，启动时无需再传；未传则采用内容寻址，相同输入保持稳定。清理仍按引用和回滚版本保留，没有永久历史版本注册。

相关且已运行的消费者只有生成文件挂载变化才参与应用，不额外拉取或构建镜像。若同时有环境变量、端口、镜像等其他待应用变更，要求显式选择该消费者；未变化或未运行消费者不启动、不初始化。默认内容寻址下，配置内容相同则路径相同，Compose 不因配置而重建；内容变化则由声明的挂载路径变化触发重建。普通配置部署不对 Nginx 执行热加载；ACME 续期仍由证书脚本负责 reload。

同次操作的选中服务通过一次原生 Compose `up` 应用，保留选中服务之间的依赖、健康等待和一次性任务完成条件；未选中的可选依赖不会因此应用待部署配置。本地镜像按阶段批量检查：规划时读取一次，拉取/构建后重新读取，应用前再确认镜像未改变。运行状态在应用后按整批检查副本数、镜像与就绪状态，维护用 `compose run` 容器不计入副本。

运行状态发现直接使用 Docker 的 Compose 项目标签，不重复加载 Compose 文件；单服务在查询时过滤，多服务在批量检查后取并集，保留旧服务和一次性容器的观测。`--debug` 会记录结构化命令的阶段与耗时，阶段信息不包含命令参数或配置内容。

每服务的恢复快照保留完整项目依赖；同次操作按快照内容复用解析结果，读取工作副本时隔离修改，跨操作重新读取磁盘。准备前后模型仍分别比较，不复用过期配置。

批量应用可能部分成功。成功模型记录真实不可变配置路径，失败项用旧模型和旧路径恢复；独立的已确认成功项可以保留。共享 bind 输入变更时关联容器随之恢复。恢复不撤销应用写入数据库或持久卷的外部副作用。


容器组依赖用于选择参与服务，真正的启动先后由 Compose `depends_on` 等依赖决定。未选中的 Nginx 不替其他容器拦截启动，实际应用 Nginx 时仍执行它自身的检查。配置检查失败不停止旧服务；后置通知失败明确报告“已应用、后置处理失败”，不反向触发部署回滚。

详见 [生命周期与文件准备](docs/lifecycle.md)。

## 相关链接

- GitHub: <https://github.com/linktools-toolkit/linktools/tree/master/linktools-cntr>
- homelab 容器仓库示例: <https://github.com/linktools-toolkit/linktools-homelab>

## 声明式集成与配置发布

导航和 OIDC 回调独立声明，使用原站点对象引用；只有一个站点时可省略引用：

```python
from linktools.cntr.ext import Flare, Nginx, ResolvedSite, load_nginx_url

return [
    Nginx.site("app.example.com", proxy="http://app:8080"),
    Flare.public("应用", "web", "应用描述", load_nginx_url(ResolvedSite.find(self))),
    Flare.bookmark("工具", "web", "https://tool.example.com", category="tool"),
]
```

常见服务使用平铺的 `endpoint` 声明主入口；首页导航按需添加：

```python
from linktools.cntr.ext import Authelia, Flare, endpoint, load_port_url
from linktools.core import ConfigRef

return endpoint(
    self,
    domain=ConfigRef("APP_DOMAIN"), proxy="http://app:8080",
    extensions=[
        Flare.links(
            Flare.public(),
            Flare.container(url=load_port_url(ConfigRef("APP_PORT", type=int, default=0), https=True)),
            name="应用", icon="web", desc="应用描述",
        ),
        Authelia.access(policy="one_factor"),
    ],
)
```

`endpoint` 不需要站点标识，不接收导航信息，也不自动生成导航。
只有首页应用省略 URL 时关联本站；扩展中的相对 URL 按标准规则绑定本站，
URL 先通过标准 format 展开 `{base_url}`，再按消费方要求校验；
OIDC 回调必须包含 scheme 和 host，普通 path 不自动补全。独立绝对地址保留，
`None` 和空字符串不生成导航。
`Flare.links` 仅共享省略的显示字段，直连地址仍自行指定。两者返回普通元组，
可以直接作为数组元素；框架按声明顺序统一展开列表/元组，不需要 `*`。
同一容器可以返回多个 endpoint。跨声明引用时保存原 endpoint 对象，
例如 `load_nginx_url(ResolvedSite.find(self, self.proxy_endpoint))`；多站点省略引用会明确报错。
`ResolvedSite.find` 返回 ConfigLazy，由 Config.resolve 执行查找；直接读取站点属性前先解析。
URL/端口参数接收字面值或 ConfigValue；配置键显式使用 ConfigRef。
授权规则归 `Authelia.access`，OIDC 回调由 `Authelia.oidc` 声明准确的绝对地址。

`Flare.public` 创建带描述的应用；`Flare.container(name, icon, url)` 创建容器分区书签；
`Flare.bookmark` 支持自定义分区。
使用 `Flare.category("tool", "工具", order=5)` 可进一步设置分区标题和顺序。
域名配置使用 `ConfigField(provider=Nginx.domain(self))`。
扩展声明与 URL 工厂位于 `ext/` 包中；容器在已有准备、检查回调中处理自己的输入，
服务应用、文件变更判断和恢复统一由框架负责。
导航 URL 不负责注册代理；仅 endpoint 内省略 URL 的首页应用关联该主入口。
`auth_bypass` 与 `waf_bypass` 分别控制认证和 WAF 路径旁路；自定义模板保留 nginx 原生路由语义。
详见 [集成协议](docs/integrations.md)。

### Nginx 与 SafeLine 网络

SafeLine 管理网 `safeline-ce` 使用 `SAFELINE_SUBNET_PREFIX`，默认 `172.22.222`。
已有 `172.22.242.0/24` 网络若不迁移，升级前请显式设置 `SAFELINE_SUBNET_PREFIX=172.22.242`。
Nginx 不加入管理网。只有管理服务额外加入现有 `nginx` 网络，管理域名和 SSO 仍通过 Nginx 反代。

SafeLine 另建私有桥接网 `safeline-origin`，只接入 Nginx（`.253`）和 Tengine（`.254`）。
业务网默认 `172.22.223.0/24`；与现有网络冲突时，在部署前修改
`SAFELINE_ORIGIN_SUBNET_PREFIX`。雷池防护站点的源站填该网的 Nginx 固定地址，
默认 `http://172.22.223.253:8000`；已保存的 `http://nginx:8000` 需在雷池中改一次，
不会自动迁移。部署时同时应用 Nginx 和 SafeLine 的配置，使两端接入同一业务网。

回源端口只走业务/认证路由，不再次进入 WAF，也不跳转 HTTPS。入口覆盖 `X-Forwarded-For` 为真实客户端地址；SafeLine 保留 Host 并按原生 `$proxy_add_x_forwarded_for` 追加代理地址。
该端口不发布到宿主机，仍仅允许 Tengine 的精确 TCP 来源；realip 递归仅信任 `.253`、`.254` 两个代理，不信任整个网段。无需私有回源头，也不因缺少客户端身份直接返回 400；认证与业务按自身规则处理。
不能把回源指向 Nginx 的公开入口，否则会形成循环。

SafeLine 首次渲染时生成并保存两份独立的内部凭据：Detector、Luigi 和 FVM 共用
`SAFELINE_DETECTOR_MGMT_TOKEN`，管理服务和 Tengine 共用
`SAFELINE_MGT_INTERNAL_TOKEN`。它们不使用网页 API Token。升级时用更新后的 Compose
重建相关 SafeLine 容器，单纯重启不会更新容器环境。
详见 [网络与回源契约](docs/integrations.md#nginx-and-safeline-networks)。

### Upgrading renamed configuration keys

Run `ct-cntr config migrate` once before using the new configuration contract.
It atomically moves persisted keys without resolving providers; conflicting
values are reported instead of overwritten. Update environment variables and
profile configuration separately before starting containers. Configuration
inspection and editing remain available before migration; planning and
execution reject old keys for installed components.

The canonical boolean keys are `NGINX_HTTPS_ENABLED`, `NGINX_AUTH_ENABLED`,
`NGINX_WAF_ENABLED`, `NGINX_WILDCARD_DOMAIN_ENABLED`,
`AUTHELIA_ADMIN_AUTH_ENABLED`, `SAFELINE_AUTH_ENABLED`,
`PORTAINER_AUTH_ENABLED`, `FLARE_AUTH_ENABLED` and `FLARE_LOGIN_ENABLED`.
The advertised direct-access host is `CNTR_HOST`, distinct from native `DOCKER_HOST`. Old names are not runtime aliases. Service declarations retain
`auth=True/False/None` and `waf=True/False/None`; for additional policy
parameters use `Nginx.Auth(enabled=..., bypass=..., headers=...)` or
`Nginx.Waf(enabled=..., bypass=...)`. The policy objects default to inheritance (None); only explicitly request True/False when needed.
Existing native application environment variable names are unaffected.

`fields` and `extra_fields` declare configuration metadata without resolving
providers. Optional ACME provider credentials remain in `extra_fields` and are
only loaded for the selected provider when needed by an operation. A command
freezes its DNS credential payload together with the generated build digest.
`config list` and `config explain` inspect available explicit/static values;
`config get` resolves the requested value. `config validate` checks stored
value types, irrespective of a higher-priority runtime override; migration
readiness is checked separately when planning or preparing an operation.
Invocation environment overrides runtime settings, then persisted values,
then the process profile defaults (bootstrap storage paths remain separate).


The redundant derived Nginx scheme/port defaults have been removed. Consumers
use the resolved endpoint URL; the root index URL derives from actual HTTPS
policy and listener ports. If an old deployment explicitly overrode
`NGINX_DEFAULT_SCHEME` or `NGINX_DEFAULT_PORT`, migrate the intended root
index destination to `NGINX_INDEX_URL` and remove the old keys from storage,
profile and environment. Normal derived defaults need no migration.


`DOCKER_SUDO_ENABLED` determines whether Docker requests privilege on platforms
where sudo is needed; it does not describe the daemon's rootless mode. The
runtime backend is always Docker and its status identifies it as such.
`COMPOSE_RESTART` and `COMPOSE_LOGGING` use the native Compose value shape;
an explicitly supplied service restart or logging configuration wins.
`config migrate` converts the previous `DOCKER_TYPE`/`CONTAINER_TYPE` choice
and service-default logging fields atomically, preserving configured values.
