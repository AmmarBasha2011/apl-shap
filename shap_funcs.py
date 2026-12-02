"""مولّد تلقائياً — مكتبة shap لـ APL.

شرح قرارات نماذج التعلم الآلي.

كل الأسماء وُلّدت آلياً من معرّفات الحزمة الحقيقية shap، وتُرجم كل اسم إلى مسار
Python كامل. كل عنصر يشير إلى كائن Python حقيقي في الحزمة.
"""

import re

SHAP_FUNCS = {
    "شاب_بينتشمارك_بلوتس_بلوت_جريدس": "shap.benchmark.plots.plot_grids",
    "شاب_بينتشمارك_بلوتس_بلوت_كورف": "shap.benchmark.plots.plot_curve",
    "شاب_بينتشمارك_بلوتس_بلوت_هومان": "shap.benchmark.plots.plot_human",
    "شاب_بينتشمارك_بلوتس_جلب_متري_اتر": "shap.benchmark.plots.get_metric_attr",
    "شاب_بينتشمارك_بلوتس_جلب_ميثود_كولور": "shap.benchmark.plots.get_method_color",
    "شاب_بينتشمارك_بلوتس_جلب_ميثود_لينيستيل": "shap.benchmark.plots.get_method_linestyle",
    "شاب_بينتشمارك_بلوتس_ماك_جريد": "shap.benchmark.plots.make_grid",
    "شاب_بينتشمارك_موديلس_كريك_جبم": "shap.benchmark.models.cric__gbm",
    "شاب_بينتشمارك_موديلس_كريك_ديسيسيون_تري": "shap.benchmark.models.cric__decision_tree",
    "شاب_بينتشمارك_موديلس_كريك_ريدج": "shap.benchmark.models.cric__ridge",
    "شاب_بينتشمارك_موديلس_كريك_عشوائي_فوريست": "shap.benchmark.models.cric__random_forest",
    "شاب_بينتشمارك_موديلس_كريك_فن": "shap.benchmark.models.cric__ffnn",
    "شاب_بينتشمارك_موديلس_كريك_لاسو": "shap.benchmark.models.cric__lasso",
    "شاب_بينتشمارك_موديلس_كورجراوبس_60_جبم": "shap.benchmark.models.corrgroups60__gbm",
    "شاب_بينتشمارك_موديلس_كورجراوبس_60_ديسيسيون_تري": "shap.benchmark.models.corrgroups60__decision_tree",
    "شاب_بينتشمارك_موديلس_كورجراوبس_60_ريدج": "shap.benchmark.models.corrgroups60__ridge",
    "شاب_بينتشمارك_موديلس_كورجراوبس_60_عشوائي_فوريست": "shap.benchmark.models.corrgroups60__random_forest",
    "شاب_بينتشمارك_موديلس_كورجراوبس_60_فن": "shap.benchmark.models.corrgroups60__ffnn",
    "شاب_بينتشمارك_موديلس_كورجراوبس_60_لاسو": "shap.benchmark.models.corrgroups60__lasso",
    "شاب_بينتشمارك_موديلس_كيراس_وراب": "shap.benchmark.models.KerasWrap",
    "شاب_بينتشمارك_موديلس_كيراس_وراب_بريديكت": "shap.benchmark.models.KerasWrap.predict",
    "شاب_بينتشمارك_موديلس_كيراس_وراب_فيت": "shap.benchmark.models.KerasWrap.fit",
    "شاب_بينتشمارك_موديلس_هومان_ديسيسيون_تري": "shap.benchmark.models.human__decision_tree",
    "شاب_بينتشمارك_موديلس_ينديبيندينتلينير_60_جبم": "shap.benchmark.models.independentlinear60__gbm",
    "شاب_بينتشمارك_موديلس_ينديبيندينتلينير_60_ديسيسيون_تري": "shap.benchmark.models.independentlinear60__decision_tree",
    "شاب_بينتشمارك_موديلس_ينديبيندينتلينير_60_ريدج": "shap.benchmark.models.independentlinear60__ridge",
    "شاب_بينتشمارك_موديلس_ينديبيندينتلينير_60_عشوائي_فوريست": "shap.benchmark.models.independentlinear60__random_forest",
    "شاب_بينتشمارك_موديلس_ينديبيندينتلينير_60_فن": "shap.benchmark.models.independentlinear60__ffnn",
    "شاب_بينتشمارك_موديلس_ينديبيندينتلينير_60_لاسو": "shap.benchmark.models.independentlinear60__lasso",
    "شاب_بينتشمارك_ميتريكس_احذف_ابسولوت_ريسامبل_ر_2": "shap.benchmark.metrics.remove_absolute_resample__r2",
    "شاب_بينتشمارك_ميتريكس_احذف_ابسولوت_ريسامبل_روك_اوك": "shap.benchmark.metrics.remove_absolute_resample__roc_auc",
    "شاب_بينتشمارك_ميتريكس_احذف_ابسولوت_ماسك_ر_2": "shap.benchmark.metrics.remove_absolute_mask__r2",
    "شاب_بينتشمارك_ميتريكس_احذف_ابسولوت_ماسك_روك_اوك": "shap.benchmark.metrics.remove_absolute_mask__roc_auc",
    "شاب_بينتشمارك_ميتريكس_احذف_ابسولوت_يمبوت_ر_2": "shap.benchmark.metrics.remove_absolute_impute__r2",
    "شاب_بينتشمارك_ميتريكس_احذف_ابسولوت_يمبوت_روك_اوك": "shap.benchmark.metrics.remove_absolute_impute__roc_auc",
    "شاب_بينتشمارك_ميتريكس_احذف_بوسيتيف_ريترين": "shap.benchmark.metrics.remove_positive_retrain",
    "شاب_بينتشمارك_ميتريكس_احذف_بوسيتيف_ريسامبل": "shap.benchmark.metrics.remove_positive_resample",
    "شاب_بينتشمارك_ميتريكس_احذف_بوسيتيف_ماسك": "shap.benchmark.metrics.remove_positive_mask",
    "شاب_بينتشمارك_ميتريكس_احذف_بوسيتيف_يمبوت": "shap.benchmark.metrics.remove_positive_impute",
    "شاب_بينتشمارك_ميتريكس_احذف_نيجاتيف_ريترين": "shap.benchmark.metrics.remove_negative_retrain",
    "شاب_بينتشمارك_ميتريكس_احذف_نيجاتيف_ريسامبل": "shap.benchmark.metrics.remove_negative_resample",
    "شاب_بينتشمارك_ميتريكس_احذف_نيجاتيف_ماسك": "shap.benchmark.metrics.remove_negative_mask",
    "شاب_بينتشمارك_ميتريكس_احذف_نيجاتيف_يمبوت": "shap.benchmark.metrics.remove_negative_impute",
    "شاب_بينتشمارك_ميتريكس_باتش_احذف_ابسولوت_ريترين_ر_2": "shap.benchmark.metrics.batch_remove_absolute_retrain__r2",
    "شاب_بينتشمارك_ميتريكس_باتش_احذف_ابسولوت_ريترين_روك_اوك": "shap.benchmark.metrics.batch_remove_absolute_retrain__roc_auc",
    "شاب_بينتشمارك_ميتريكس_باتش_كيب_ابسولوت_ريترين_ر_2": "shap.benchmark.metrics.batch_keep_absolute_retrain__r2",
    "شاب_بينتشمارك_ميتريكس_باتش_كيب_ابسولوت_ريترين_روك_اوك": "shap.benchmark.metrics.batch_keep_absolute_retrain__roc_auc",
    "شاب_بينتشمارك_ميتريكس_رونتيم": "shap.benchmark.metrics.runtime",
    "شاب_بينتشمارك_ميتريكس_كونسيستينسي_جوارانتيس": "shap.benchmark.metrics.consistency_guarantees",
    "شاب_بينتشمارك_ميتريكس_كيب_ابسولوت_ريسامبل_ر_2": "shap.benchmark.metrics.keep_absolute_resample__r2",
    "شاب_بينتشمارك_ميتريكس_كيب_ابسولوت_ريسامبل_روك_اوك": "shap.benchmark.metrics.keep_absolute_resample__roc_auc",
    "شاب_بينتشمارك_ميتريكس_كيب_ابسولوت_ماسك_ر_2": "shap.benchmark.metrics.keep_absolute_mask__r2",
    "شاب_بينتشمارك_ميتريكس_كيب_ابسولوت_ماسك_روك_اوك": "shap.benchmark.metrics.keep_absolute_mask__roc_auc",
    "شاب_بينتشمارك_ميتريكس_كيب_ابسولوت_يمبوت_ر_2": "shap.benchmark.metrics.keep_absolute_impute__r2",
    "شاب_بينتشمارك_ميتريكس_كيب_ابسولوت_يمبوت_روك_اوك": "shap.benchmark.metrics.keep_absolute_impute__roc_auc",
    "شاب_بينتشمارك_ميتريكس_كيب_بوسيتيف_ريترين": "shap.benchmark.metrics.keep_positive_retrain",
    "شاب_بينتشمارك_ميتريكس_كيب_بوسيتيف_ريسامبل": "shap.benchmark.metrics.keep_positive_resample",
    "شاب_بينتشمارك_ميتريكس_كيب_بوسيتيف_ماسك": "shap.benchmark.metrics.keep_positive_mask",
    "شاب_بينتشمارك_ميتريكس_كيب_بوسيتيف_يمبوت": "shap.benchmark.metrics.keep_positive_impute",
    "شاب_بينتشمارك_ميتريكس_كيب_نيجاتيف_ريترين": "shap.benchmark.metrics.keep_negative_retrain",
    "شاب_بينتشمارك_ميتريكس_كيب_نيجاتيف_ريسامبل": "shap.benchmark.metrics.keep_negative_resample",
    "شاب_بينتشمارك_ميتريكس_كيب_نيجاتيف_ماسك": "shap.benchmark.metrics.keep_negative_mask",
    "شاب_بينتشمارك_ميتريكس_كيب_نيجاتيف_يمبوت": "shap.benchmark.metrics.keep_negative_impute",
    "شاب_بينتشمارك_ميتريكس_لوكال_اكوراسي": "shap.benchmark.metrics.local_accuracy",
    "شاب_بينتشمارك_ميتريكس_هومان_اند_00": "shap.benchmark.metrics.human_and_00",
    "شاب_بينتشمارك_ميتريكس_هومان_اند_01": "shap.benchmark.metrics.human_and_01",
    "شاب_بينتشمارك_ميتريكس_هومان_اند_11": "shap.benchmark.metrics.human_and_11",
    "شاب_بينتشمارك_ميتريكس_هومان_كسور_00": "shap.benchmark.metrics.human_xor_00",
    "شاب_بينتشمارك_ميتريكس_هومان_كسور_01": "shap.benchmark.metrics.human_xor_01",
    "شاب_بينتشمارك_ميتريكس_هومان_كسور_11": "shap.benchmark.metrics.human_xor_11",
    "شاب_بينتشمارك_ميتريكس_هومان_مجموع_00": "shap.benchmark.metrics.human_sum_00",
    "شاب_بينتشمارك_ميتريكس_هومان_مجموع_01": "shap.benchmark.metrics.human_sum_01",
    "شاب_بينتشمارك_ميتريكس_هومان_مجموع_11": "shap.benchmark.metrics.human_sum_11",
    "شاب_بينتشمارك_ميتريكس_هومان_ور_00": "shap.benchmark.metrics.human_or_00",
    "شاب_بينتشمارك_ميتريكس_هومان_ور_01": "shap.benchmark.metrics.human_or_01",
    "شاب_بينتشمارك_ميتريكس_هومان_ور_11": "shap.benchmark.metrics.human_or_11",
    "شاب_بينتشمارك_ميثودس_تري_جين": "shap.benchmark.methods.tree_gain",
    "شاب_بينتشمارك_ميثودس_تري_شاب_تري_مسار_ديبيندينت": "shap.benchmark.methods.tree_shap_tree_path_dependent",
    "شاب_بينتشمارك_ميثودس_تري_شاب_ينديبيندينت_200": "shap.benchmark.methods.tree_shap_independent_200",
    "شاب_بينتشمارك_ميثودس_تري_مابل": "shap.benchmark.methods.tree_maple",
    "شاب_بينتشمارك_ميثودس_ديب_شاب": "shap.benchmark.methods.deep_shap",
    "شاب_بينتشمارك_ميثودس_ساباس": "shap.benchmark.methods.saabas",
    "شاب_بينتشمارك_ميثودس_سامبلينج_شاب_1000": "shap.benchmark.methods.sampling_shap_1000",
    "شاب_بينتشمارك_ميثودس_عشوائي": "shap.benchmark.methods.random",
    "شاب_بينتشمارك_ميثودس_كويف": "shap.benchmark.methods.coef",
    "شاب_بينتشمارك_ميثودس_كيرنيل_شاب_1000_مينريف": "shap.benchmark.methods.kernel_shap_1000_meanref",
    "شاب_بينتشمارك_ميثودس_ليم_تابولار_ريجريسيون_1000": "shap.benchmark.methods.lime_tabular_regression_1000",
    "شاب_بينتشمارك_ميثودس_ليم_تابولار_كلاسيفيكاتيون_1000": "shap.benchmark.methods.lime_tabular_classification_1000",
    "شاب_بينتشمارك_ميثودس_لينير_شاب_كور": "shap.benchmark.methods.linear_shap_corr",
    "شاب_بينتشمارك_ميثودس_لينير_شاب_يند": "shap.benchmark.methods.linear_shap_ind",
    "شاب_بينتشمارك_ميثودس_مابل": "shap.benchmark.methods.maple",
    "شاب_بينتشمارك_ميثودس_متوسط_ابس_تري_شاب": "shap.benchmark.methods.mean_abs_tree_shap",
    "شاب_بينتشمارك_ميثودس_يكسبيكتيد_جرادينتس": "shap.benchmark.methods.expected_gradients",
    "شاب_بينتشمارك_ميسوريس_إلى_اري": "shap.benchmark.measures.to_array",
    "شاب_بينتشمارك_ميسوريس_احذف_ريترين": "shap.benchmark.measures.remove_retrain",
    "شاب_بينتشمارك_ميسوريس_احذف_ريسامبل": "shap.benchmark.measures.remove_resample",
    "شاب_بينتشمارك_ميسوريس_احذف_ماسك": "shap.benchmark.measures.remove_mask",
    "شاب_بينتشمارك_ميسوريس_احذف_يمبوت": "shap.benchmark.measures.remove_impute",
    "شاب_بينتشمارك_ميسوريس_باتش_احذف_ريترين": "shap.benchmark.measures.batch_remove_retrain",
    "شاب_بينتشمارك_ميسوريس_باتش_كيب_ريترين": "shap.benchmark.measures.batch_keep_retrain",
    "شاب_بينتشمارك_ميسوريس_ستريب_قائمة": "shap.benchmark.measures.strip_list",
    "شاب_بينتشمارك_ميسوريس_كونست_راند": "shap.benchmark.measures.const_rand",
    "شاب_بينتشمارك_ميسوريس_كونست_شوفل": "shap.benchmark.measures.const_shuffle",
    "شاب_بينتشمارك_ميسوريس_كيب_ريترين": "shap.benchmark.measures.keep_retrain",
    "شاب_بينتشمارك_ميسوريس_كيب_ريسامبل": "shap.benchmark.measures.keep_resample",
    "شاب_بينتشمارك_ميسوريس_كيب_ماسك": "shap.benchmark.measures.keep_mask",
    "شاب_بينتشمارك_ميسوريس_كيب_يمبوت": "shap.benchmark.measures.keep_impute",
    "شاب_بينتشمارك_ميسوريس_لوكال_اكوراسي": "shap.benchmark.measures.local_accuracy",
    "شاب_بينتشمارك_يكسبيريمينتس_شغّل_ريموت_يكسبيريمينتس": "shap.benchmark.experiments.run_remote_experiments",
    "شاب_بينتشمارك_يكسبيريمينتس_شغّل_يكسبيريمينت": "shap.benchmark.experiments.run_experiment",
    "شاب_بينتشمارك_يكسبيريمينتس_شغّل_يكسبيريمينتس": "shap.benchmark.experiments.run_experiments",
    "شاب_بينتشمارك_يكسبيريمينتس_شغّل_يكسبيريمينتس_هيلبير": "shap.benchmark.experiments.run_experiments_helper",
    "شاب_بينتشمارك_يكسبيريمينتس_يكسبيريمينتس": "shap.benchmark.experiments.experiments",
    "شاب_داتاسيتس_ا_1_ا": "shap.datasets.a1a",
    "شاب_داتاسيتس_ادولت": "shap.datasets.adult",
    "شاب_داتاسيتس_ديابيتيس": "shap.datasets.diabetes",
    "شاب_داتاسيتس_ذاكرة_مؤقتة": "shap.datasets.cache",
    "شاب_داتاسيتس_رانك": "shap.datasets.rank",
    "شاب_داتاسيتس_كاليفورنيا": "shap.datasets.california",
    "شاب_داتاسيتس_كورجراوبس_60": "shap.datasets.corrgroups60",
    "شاب_داتاسيتس_كومونيتيساندكريم": "shap.datasets.communitiesandcrime",
    "شاب_داتاسيتس_لينيرود": "shap.datasets.linnerud",
    "شاب_داتاسيتس_نهانيسي": "shap.datasets.nhanesi",
    "شاب_داتاسيتس_يريس": "shap.datasets.iris",
    "شاب_داتاسيتس_يماجينيت_50": "shap.datasets.imagenet50",
    "شاب_داتاسيتس_يمدب": "shap.datasets.imdb",
    "شاب_داتاسيتس_ينديبيندينتلينير_60": "shap.datasets.independentlinear60",
    "شاب_وتيلس_ترانسفورميرس_بارس_بريفيكس_سوفيكس_فور_توكينيزير": "shap.utils.transformers.parse_prefix_suffix_for_tokenizer",
    "شاب_وتيلس_ترانسفورميرس_جيتاتر_سيلينت": "shap.utils.transformers.getattr_silent",
    "شاب_وتيلس_ترانسفورميرس_هل_ترانسفورميرس_لم": "shap.utils.transformers.is_transformers_lm",
    "شاب_وتيلس_يماج_أضف_عينة_يماجيس": "shap.utils.image.add_sample_images",
    "شاب_وتيلس_يماج_تشيك_فاليد_يماج": "shap.utils.image.check_valid_image",
    "شاب_وتيلس_يماج_حمّل_يماج": "shap.utils.image.load_image",
    "شاب_وتيلس_يماج_ديسبلي_جريد_بلوت": "shap.utils.image.display_grid_plot",
    "شاب_وتيلس_يماج_ريسيز_يماج": "shap.utils.image.resize_image",
    "شاب_وتيلس_يماج_ساف_يماج": "shap.utils.image.save_image",
    "شاب_وتيلس_يماج_ماك_دير": "shap.utils.image.make_dir",
    "شاب_وتيلس_يماج_هل_يمبتي": "shap.utils.image.is_empty",
    "شاب_ونسوبورتيد": "shap.unsupported",
    "شاب_ونسوبورتيد_مودول": "shap.UnsupportedModule",
    "شاب_يكسبلينيرس_بيتري_تري": "shap.explainers.pytree.Tree",
    "شاب_يكسبلينيرس_بيتري_تري_شاب_ريكورسيف": "shap.explainers.pytree.tree_shap_recursive",
    "شاب_يكسبلينيرس_بيتري_تري_يكسبلينير": "shap.explainers.pytree.TreeExplainer",
    "شاب_يكسبلينيرس_بيتري_تري_يكسبلينير_تري_شاب": "shap.explainers.pytree.TreeExplainer.tree_shap",
    "شاب_يكسبلينيرس_بيتري_تري_يكسبلينير_شاب_قيم": "shap.explainers.pytree.TreeExplainer.shap_values",
    "شاب_يكسبلينيرس_بيتري_تري_يكسبلينير_شاب_ينتيراكتيون_قيم": "shap.explainers.pytree.TreeExplainer.shap_interaction_values",
    "شاب_يكسبلينيرس_بيتري_كومبوت_يكسبيكتاتيونس": "shap.explainers.pytree.compute_expectations",
    "شاب_يكسبلينيرس_بيتري_مدّد_مسار": "shap.explainers.pytree.extend_path",
    "شاب_يكسبلينيرس_بيتري_ونواوند_مسار_مجموع": "shap.explainers.pytree.unwound_path_sum",
    "شاب_يكسبلينيرس_بيتري_ونويند_مسار": "shap.explainers.pytree.unwind_path",
}

SHAP_CONSTS = {
    "شاب_داتاسيتس_TYPE_تشيكينج": "shap.datasets.TYPE_CHECKING",
}

IMPORT_MODULES = ['shap', 'shap.benchmark.experiments', 'shap.benchmark.measures', 'shap.benchmark.methods', 'shap.benchmark.metrics', 'shap.benchmark.models', 'shap.benchmark.plots', 'shap.datasets', 'shap.explainers.pytree', 'shap.utils.image', 'shap.utils.transformers']
IMPORT_CHECK = r"(?<![\w.])(?:shap)\."
IMPORT_STATEMENT = "import " + ", ".join(IMPORT_MODULES)

SHAP_HELP = [
    "# shap - شرح قرارات نماذج التعلم الآلي",
]

_SHAP_TOKEN = re.compile(
    r"(?P<dot>\.)?"
    r"(?P<word>(?!\d)[\w\u064B-\u065F\u0670]+)"
    r"(?P<open>\s*\()?"
)

USER_NAMES = set()


def _shap_replace(match):
    dot = match.group("dot")
    word = match.group("word")
    open_paren = match.group("open")
    if word in USER_NAMES:
        return match.group(0)
    if dot:
        return match.group(0)
    if word in SHAP_CONSTS:
        return SHAP_CONSTS[word]
    if word in SHAP_FUNCS:
        return SHAP_FUNCS[word] + (open_paren or "")
    return match.group(0)


def SHAP_SUBSTITUTE(text):
    """يترجم كلمات المكتبة في نص واحد ويُرجع المترجم."""
    if not text:
        return text
    return _SHAP_TOKEN.sub(_shap_replace, text)
