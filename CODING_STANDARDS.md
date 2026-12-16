# Coding Standards

本文件是 Cassiopeia 的编码硬规则入口。实现、评审与编排代理在写代码或评审代码前都必须遵守。

**规则违反是硬伤。** 评审者与编排者无权跳过或豁免任何一条规则，包括以「与现有代码一致」「现有代码也这样写」为由。现有代码不是先例：违反规则的现有代码要么修正，要么通过 ADR 显式记录偏离（见 `docs/adr/`）。

## 四条 Python 硬规则

来源：全局规则文件 `~/.claude/rules/python.md`（适用于所有 `*.py` 文件）。以下 R1、R2、R4、R6 由风格检查命令 `PYTHONPATH=src python -m cassiopeia.stylecheck` 机械检查。

### R1 除 `main` 外不得有模块级自由函数

- 业务或领域逻辑必须封装在对象方法中。
- 模块级 `def` 只允许 `main` 与最小化的 `if __name__ == "__main__":` 入口胶水。

### R2 不得使用实现继承

- 不得为复用实现而继承；把可复用行为提取为注入的成员对象。
- 用 `typing.Protocol` 或 `abc.ABC`（`@abstractmethod`）定义接口；调用方依赖接口而非具体实现。
- 不得建立深层继承层级，不得仅为共享工具方法而继承。
- 例外仅限第三方框架要求的基类（如 `torch.nn.Module`、`monai.transforms.Transform`、`diffusers.ModelMixin`）以及 `abc.ABC`、`typing.Protocol`。

### R4 不得有 Helper 类或私有类

- 每个类都必须建模一个有意义的领域概念、应用角色、接口、策略、服务、仓库、适配器、网关或基础设施组件。
- 不得创建 `Helper`、`Utils`、`Utility`、`Common`、`Misc`、`Tools` 等通用工具类。
- 不得创建以下划线开头的模块私有类（如 `_Parser`、`_State`），不得用嵌套类隐藏实现细节。
- 不得仅为缩短方法或满足其他结构规则而抽类；类名必须能回答「这个对象代表什么概念或架构角色」。

### R6 Import 规则

- 使用绝对导入，不使用相对导入。
- 不得用 `try`/`except` 包裹 import；所需依赖必须显式安装。
- 所有 import 放在文件顶部，不得在函数或方法内 import。

## 其他 Python 硬规则

来源同上（`~/.claude/rules/python.md`）。

### R3 不得有大型单体类

- 一个类最多拥有 10 个实例属性（包括依赖、配置对象与保存在 `self` 上的可变状态）。
- 超过时拆成内聚的协作者并通过组合注入；每个拆出的类必须有清晰职责或领域概念。
- 不得把无关属性塞进 `dict`、`context`、`state`、`data`、`options` 等无结构容器来绕过限制。
- 纯数据结构（dataclass、DTO、配置 schema、序列化模型、ORM 实体、框架要求的容器）在不含实质业务或编排逻辑时豁免。

### R5 包名不得含下划线

- 用嵌套包（`xxx/yyy`）代替 `xxx_yyy` 形式的包名。

## 架构规则

来源：全局规则文件 `~/.claude/rules/architecture.md`。

- **内层/外层按变更原因分离**：内层（核心）因业务原因变化——领域模型、业务规则、用例及其拥有的接口；外层（适配器）因技术原因变化——数据库实现、Web/API 层、外部格式、I/O。
- **内层按业务模块分组**，不按技术层分组，也不按单个用例分包。共享同一领域模型的用例放进同一个业务包；包内按文件保留 `model`（规则）、`use_case`（流程）、`repository`（接口）分层。
- **依赖方向只向内**：内层定义接口，外层实现接口（依赖倒置）；内层代码不得 import 外层实现。
- **富领域模型**：`model` 拥有状态与所有守护状态的规则（私有字段、行为方法、保持非法状态不可表示的构造/工厂）；用例只做加载 → 调用模型方法 → 持久化以及 I/O 与事务协调，业务分支下沉到模型。

当前 v1 的模块布局偏离本规则，偏离已由 ADR 记录并另行排期重排，见 `docs/adr/0006-v1-module-layout-deviation.md`。

## 豁免清单

以下构造豁免对应规则；豁免仅限所列情形，不是一般性放行。

- `main` 与 `if __name__ == "__main__":` 入口（R1）。
- `@dataclass`、`NamedTuple`、`enum.Enum`、`typing.Protocol`、`abc.ABC`、类型别名、模块级常量（R1）。
- pytest fixture 与测试辅助函数（仅 `tests/`，R1）。
- `tests/` 仍强制 R2、R4、R6。
- 第三方框架要求的基类、`abc.ABC`、`typing.Protocol`（R2）。
- 不含实质业务或编排逻辑的纯数据结构（R3）。

## 引用来源

- Python 规则：全局规则文件 `~/.claude/rules/python.md`。
- 架构规则：全局规则文件 `~/.claude/rules/architecture.md`。
- 架构决策：`docs/adr/`（包布局决策见 ADR 0006）。
- 规格与设计：GitHub issue（`ACautomata/Cassiopeia`）或 `docs/`。

## 文档与路径约定

- 代码与文档不得引用仓库外路径（例如临时目录或个人目录的绝对路径）；规格与设计以 GitHub issue 或 `docs/` 为准。
- 上述「引用来源」中指向全局规则文件的路径是规则来源引用，不是设计文档引用。
