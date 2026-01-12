import pandas as pd
import numpy as np
from typing import List, Dict, Tuple, Optional, Any
from datetime import datetime
import warnings
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
import shap

class AttributionAnalyzer:
    """归因分析器"""
    
    def __init__(self, config: Dict):
        """
        初始化归因分析器
        
        Args:
            config: 配置字典
        """
        self.config = config
    
    def analyze_performance_attribution(self,
                                       returns: pd.Series,
                                       factor_returns: pd.DataFrame,
                                       benchmark_returns: Optional[pd.Series] = None) -> Dict:
        """
        分析绩效归因
        
        Args:
            returns: 策略收益率
            factor_returns: 因子收益率DataFrame
            benchmark_returns: 基准收益率（可选）
            
        Returns:
            绩效归因结果
        """
        results = {
            'factor_attribution': {},
            'timing_attribution': {},
            'selection_attribution': {},
            'summary': {}
        }
        
        if returns.empty or factor_returns.empty:
            return results
        
        # 对齐数据
        aligned_data = pd.concat([returns, factor_returns], axis=1, join='inner')
        if aligned_data.empty:
            return results
        
        strategy_returns = aligned_data.iloc[:, 0]
        factor_data = aligned_data.iloc[:, 1:]
        
        # 1. 因子归因
        factor_attribution = self._perform_factor_attribution(strategy_returns, factor_data)
        results['factor_attribution'] = factor_attribution
        
        # 2. 市场择时归因（如果有基准）
        if benchmark_returns is not None:
            timing_attribution = self._perform_timing_attribution(strategy_returns, benchmark_returns)
            results['timing_attribution'] = timing_attribution
        
        # 3. 选股归因
        selection_attribution = self._perform_selection_attribution(strategy_returns, factor_data)
        results['selection_attribution'] = selection_attribution
        
        # 4. 总结
        results['summary'] = self._summarize_attribution(
            factor_attribution, 
            timing_attribution if 'timing_attribution' in results else {},
            selection_attribution
        )
        
        return results
    
    def _perform_factor_attribution(self,
                                  strategy_returns: pd.Series,
                                  factor_returns: pd.DataFrame) -> Dict:
        """执行因子归因"""
        try:
            # 使用线性回归进行因子归因
            model = LinearRegression()
            model.fit(factor_returns, strategy_returns)
            
            # 计算因子暴露
            factor_exposures = pd.Series(model.coef_, index=factor_returns.columns)
            
            # 计算因子贡献
            factor_contributions = {}
            total_variance = np.var(strategy_returns)
            
            for factor in factor_returns.columns:
                factor_contribution = factor_exposures[factor] * np.cov(
                    strategy_returns, factor_returns[factor]
                )[0, 1]
                
                if total_variance > 0:
                    contribution_pct = factor_contribution / total_variance * 100
                else:
                    contribution_pct = 0
                
                factor_contributions[factor] = {
                    'exposure': factor_exposures[factor],
                    'contribution': factor_contribution,
                    'contribution_pct': contribution_pct,
                    'correlation': np.corrcoef(strategy_returns, factor_returns[factor])[0, 1]
                }
            
            # 回归统计
            r_squared = model.score(factor_returns, strategy_returns)
            intercept = model.intercept_
            
            return {
                'factor_exposures': factor_exposures.to_dict(),
                'factor_contributions': factor_contributions,
                'r_squared': r_squared,
                'intercept': intercept,
                'residual_std': np.std(strategy_returns - model.predict(factor_returns)),
                'total_variance_explained': r_squared * 100
            }
        except Exception as e:
            return {'error': str(e)}
    
    def _perform_timing_attribution(self,
                                  strategy_returns: pd.Series,
                                  benchmark_returns: pd.Series) -> Dict:
        """执行择时归因"""
        # 对齐数据
        aligned_data = pd.concat([strategy_returns, benchmark_returns], axis=1, join='inner')
        if aligned_data.empty:
            return {}
        
        strategy = aligned_data.iloc[:, 0]
        benchmark = aligned_data.iloc[:, 1]
        
        # 计算Beta
        if len(strategy) > 1:
            cov_matrix = np.cov(strategy, benchmark)
            beta = cov_matrix[0, 1] / cov_matrix[1, 1]
            
            # 计算择时收益
            market_timing_return = self._calculate_market_timing_return(strategy, benchmark, beta)
            
            # 计算择时技能
            timing_skill = self._calculate_timing_skill(strategy, benchmark)
            
            return {
                'beta': beta,
                'market_timing_return': market_timing_return,
                'timing_skill': timing_skill,
                'excess_return_vs_benchmark': (strategy.mean() - benchmark.mean()) * 252,
                'information_ratio': self._calculate_information_ratio(strategy, benchmark)
            }
        else:
            return {}
    
    def _calculate_market_timing_return(self,
                                      strategy_returns: pd.Series,
                                      benchmark_returns: pd.Series,
                                      beta: float) -> float:
        """计算市场择时收益"""
        # 简化的择时收益计算
        excess_strategy = strategy_returns - benchmark_returns * beta
        timing_return = excess_strategy.mean() * 252
        
        return timing_return
    
    def _calculate_timing_skill(self,
                              strategy_returns: pd.Series,
                              benchmark_returns: pd.Series) -> float:
        """计算择时技能"""
        # 使用Henriksson-Merton模型
        try:
            # 创建虚拟变量：市场上涨时为1，否则为0
            market_up = (benchmark_returns > 0).astype(int)
            
            # 回归: 策略收益 = alpha + beta1*市场收益 + beta2*市场收益*虚拟变量
            X = pd.DataFrame({
                'market': benchmark_returns,
                'timing': benchmark_returns * market_up
            })
            
            model = LinearRegression()
            model.fit(X, strategy_returns)
            
            # 择时系数（beta2）的显著性
            timing_coef = model.coef_[1]
            timing_p_value = self._calculate_coef_p_value(model, X, strategy_returns, 1)
            
            return {
                'timing_coefficient': timing_coef,
                'timing_p_value': timing_p_value,
                'has_timing_skill': timing_p_value < 0.05 and timing_coef > 0
            }
        except:
            return {'timing_coefficient': 0, 'timing_p_value': 1, 'has_timing_skill': False}
    
    def _calculate_coef_p_value(self, model, X, y, coef_idx):
        """计算回归系数的p值"""
        try:
            from sklearn.utils import resample
            
            # 使用bootstrap计算p值
            n_bootstraps = 100
            coefs = []
            
            for _ in range(n_bootstraps):
                X_resampled, y_resampled = resample(X, y)
                model_temp = LinearRegression()
                model_temp.fit(X_resampled, y_resampled)
                coefs.append(model_temp.coef_[coef_idx])
            
            # 计算p值（双边检验）
            observed_coef = model.coef_[coef_idx]
            p_value = 2 * min(
                (np.array(coefs) <= 0).mean() if observed_coef > 0 else (np.array(coefs) >= 0).mean(),
                (np.array(coefs) >= 0).mean() if observed_coef > 0 else (np.array(coefs) <= 0).mean()
            )
            
            return p_value
        except:
            return 1.0
    
    def _calculate_information_ratio(self,
                                   strategy_returns: pd.Series,
                                   benchmark_returns: pd.Series) -> float:
        """计算信息比率"""
        excess_returns = strategy_returns - benchmark_returns
        if excess_returns.std() > 0:
            return excess_returns.mean() / excess_returns.std() * np.sqrt(252)
        return 0.0
    
    def _perform_selection_attribution(self,
                                     strategy_returns: pd.Series,
                                     factor_returns: pd.DataFrame) -> Dict:
        """执行选股归因"""
        try:
            # 使用随机森林估计因子重要性
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(factor_returns, strategy_returns)
            
            # 计算特征重要性
            feature_importance = pd.Series(
                model.feature_importances_,
                index=factor_returns.columns
            ).sort_values(ascending=False)
            
            # 计算选择能力
            selection_ability = self._calculate_selection_ability(strategy_returns, factor_returns)
            
            # 计算主动风险
            active_risk = strategy_returns.std() * np.sqrt(252)
            
            return {
                'feature_importance': feature_importance.to_dict(),
                'selection_ability': selection_ability,
                'active_risk': active_risk,
                'r_squared': model.score(factor_returns, strategy_returns),
                'top_factors': feature_importance.head(5).index.tolist()
            }
        except Exception as e:
            return {'error': str(e)}
    
    def _calculate_selection_ability(self,
                                   strategy_returns: pd.Series,
                                   factor_returns: pd.DataFrame) -> Dict:
        """计算选股能力"""
        # 计算信息系数（IC）
        try:
            # 使用因子得分和收益的秩相关系数
            ic_values = []
            for factor in factor_returns.columns:
                factor_rank = factor_returns[factor].rank()
                return_rank = strategy_returns.rank()
                ic = factor_rank.corr(return_rank)
                ic_values.append(ic)
            
            mean_ic = np.mean(ic_values) if ic_values else 0
            ic_ir = mean_ic * np.sqrt(len(strategy_returns)) if len(strategy_returns) > 0 else 0
            
            return {
                'mean_information_coefficient': mean_ic,
                'ic_information_ratio': ic_ir,
                'ic_std': np.std(ic_values) if ic_values else 0,
                'ic_hit_rate': (np.array(ic_values) > 0).mean() if ic_values else 0
            }
        except:
            return {
                'mean_information_coefficient': 0,
                'ic_information_ratio': 0,
                'ic_std': 0,
                'ic_hit_rate': 0
            }
    
    def _summarize_attribution(self,
                             factor_attribution: Dict,
                             timing_attribution: Dict,
                             selection_attribution: Dict) -> Dict:
        """总结归因分析"""
        summary = {
            'total_performance_explained': 0,
            'main_drivers': [],
            'strengths': [],
            'weaknesses': [],
            'recommendations': []
        }
        
        # 因子归因总结
        if 'r_squared' in factor_attribution:
            r2 = factor_attribution['r_squared']
            summary['total_performance_explained'] = r2 * 100
            
            # 识别主要驱动因子
            if 'factor_contributions' in factor_attribution:
                contributions = factor_attribution['factor_contributions']
                for factor, info in contributions.items():
                    if info['contribution_pct'] > 10:  # 贡献超过10%
                        summary['main_drivers'].append({
                            'factor': factor,
                            'contribution': info['contribution_pct'],
                            'exposure': info['exposure']
                        })
        
        # 择时能力总结
        if 'timing_skill' in timing_attribution:
            timing_skill = timing_attribution['timing_skill']
            if timing_skill.get('has_timing_skill', False):
                summary['strengths'].append('具有市场择时能力')
            else:
                summary['weaknesses'].append('缺乏市场择时能力')
        
        # 选股能力总结
        if 'selection_ability' in selection_attribution:
            selection = selection_attribution['selection_ability']
            if selection.get('mean_information_coefficient', 0) > 0.05:
                summary['strengths'].append('具有良好的选股能力')
            elif selection.get('mean_information_coefficient', 0) < 0:
                summary['weaknesses'].append('选股能力为负')
        
        # 生成建议
        if summary['total_performance_explained'] < 50:
            summary['recommendations'].append('增加解释变量或改进因子模型')
        
        if not summary['strengths']:
            summary['recommendations'].append('识别并强化策略优势')
        
        if summary['weaknesses']:
            summary['recommendations'].append(f"改进弱点: {', '.join(summary['weaknesses'])}")
        
        return summary
    
    def analyze_prediction_attribution(self,
                                     model: Any,
                                     X: pd.DataFrame,
                                     y: pd.Series,
                                     method: str = 'shap') -> Dict:
        """
        分析预测归因
        
        Args:
            model: 训练好的模型
            X: 特征数据
            y: 目标变量
            method: 归因方法 ('shap', 'permutation', 'feature_importance')
            
        Returns:
            预测归因结果
        """
        results = {
            'method': method,
            'feature_attributions': {},
            'global_importance': {},
            'interaction_effects': {},
            'summary': {}
        }
        
        if X.empty or y.empty:
            return results
        
        try:
            if method == 'shap':
                shap_results = self._calculate_shap_values(model, X, y)
                results.update(shap_results)
            elif method == 'permutation':
                perm_results = self._calculate_permutation_importance(model, X, y)
                results.update(perm_results)
            elif method == 'feature_importance':
                if hasattr(model, 'feature_importances_'):
                    fi_results = self._calculate_feature_importance(model, X)
                    results.update(fi_results)
                else:
                    results['error'] = '模型没有feature_importances_属性'
            else:
                results['error'] = f'不支持的归因方法: {method}'
            
            # 总结
            if 'global_importance' in results:
                results['summary'] = self._summarize_prediction_attribution(results['global_importance'])
            
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def _calculate_shap_values(self, model, X: pd.DataFrame, y: pd.Series) -> Dict:
        """计算SHAP值"""
        try:
            # 创建SHAP解释器
            if hasattr(model, 'predict_proba'):
                # 分类模型
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
                
                # 对于多分类，取第一个类别的SHAP值
                if isinstance(shap_values, list):
                    shap_values = shap_values[0]
            else:
                # 回归模型
                explainer = shap.TreeExplainer(model)
                shap_values = explainer.shap_values(X)
            
            # 计算特征重要性
            shap_importance = pd.DataFrame({
                'feature': X.columns,
                'importance': np.abs(shap_values).mean(axis=0)
            }).sort_values('importance', ascending=False)
            
            # 计算交互作用
            interaction_matrix = self._calculate_shap_interactions(explainer, X)
            
            return {
                'shap_values': shap_values.tolist() if isinstance(shap_values, np.ndarray) else shap_values,
                'global_importance': shap_importance.set_index('feature')['importance'].to_dict(),
                'interaction_effects': interaction_matrix,
                'expected_value': explainer.expected_value,
                'base_value': explainer.expected_value[0] if isinstance(explainer.expected_value, np.ndarray) else explainer.expected_value
            }
        except Exception as e:
            return {'error': f'SHAP计算失败: {str(e)}'}
    
    def _calculate_shap_interactions(self, explainer, X: pd.DataFrame) -> Dict:
        """计算SHAP交互作用"""
        # 简化版：使用特征之间的相关性作为交互作用的代理
        try:
            correlation_matrix = X.corr()
            interaction_dict = {}
            
            # 只取前10个特征
            top_features = X.columns[:10] if len(X.columns) > 10 else X.columns
            
            for i, feat1 in enumerate(top_features):
                for feat2 in top_features[i+1:]:
                    corr = correlation_matrix.loc[feat1, feat2]
                    if abs(corr) > 0.3:  # 只记录强相关性
                        interaction_dict[f'{feat1}_{feat2}'] = {
                            'correlation': corr,
                            'interaction_strength': abs(corr)
                        }
            
            return interaction_dict
        except:
            return {}
    
    def _calculate_permutation_importance(self, model, X: pd.DataFrame, y: pd.Series) -> Dict:
        """计算置换重要性"""
        try:
            from sklearn.inspection import permutation_importance
            
            # 计算置换重要性
            perm_importance = permutation_importance(
                model, X, y,
                n_repeats=10,
                random_state=42,
                scoring='r2' if np.issubdtype(y.dtype, np.number) else 'accuracy'
            )
            
            # 整理结果
            importance_df = pd.DataFrame({
                'feature': X.columns,
                'importance': perm_importance.importances_mean,
                'std': perm_importance.importances_std
            }).sort_values('importance', ascending=False)
            
            return {
                'global_importance': importance_df.set_index('feature')['importance'].to_dict(),
                'importance_std': importance_df.set_index('feature')['std'].to_dict(),
                'permutation_scores': perm_importance.importances.tolist()
            }
        except Exception as e:
            return {'error': f'置换重要性计算失败: {str(e)}'}
    
    def _calculate_feature_importance(self, model, X: pd.DataFrame) -> Dict:
        """计算特征重要性"""
        try:
            importance_df = pd.DataFrame({
                'feature': X.columns,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            
            return {
                'global_importance': importance_df.set_index('feature')['importance'].to_dict(),
                'feature_importances': model.feature_importances_.tolist()
            }
        except Exception as e:
            return {'error': f'特征重要性计算失败: {str(e)}'}
    
    def _summarize_prediction_attribution(self, global_importance: Dict) -> Dict:
        """总结预测归因"""
        if not global_importance:
            return {}
        
        # 排序特征重要性
        sorted_features = sorted(global_importance.items(), key=lambda x: x[1], reverse=True)
        
        summary = {
            'top_features': [feat for feat, _ in sorted_features[:5]],
            'total_features': len(global_importance),
            'importance_concentration': 0,
            'key_insights': []
        }
        
        # 计算重要性集中度
        if sorted_features:
            top_3_importance = sum(imp for _, imp in sorted_features[:3])
            total_importance = sum(global_importance.values())
            
            if total_importance > 0:
                summary['importance_concentration'] = top_3_importance / total_importance
        
        # 生成关键洞察
        if summary['importance_concentration'] > 0.7:
            summary['key_insights'].append('模型高度依赖于少数几个特征')
        
        if len(global_importance) > 20:
            low_importance_features = [feat for feat, imp in sorted_features if imp < 0.01]
            if low_importance_features:
                summary['key_insights'].append(f'{len(low_importance_features)}个特征贡献很小')
        
        return summary
    
    def analyze_risk_attribution(self,
                               portfolio_returns: pd.Series,
                               factor_returns: pd.DataFrame,
                               confidence_level: float = 0.95) -> Dict:
        """
        分析风险归因
        
        Args:
            portfolio_returns: 组合收益率
            factor_returns: 因子收益率
            confidence_level: 置信水平
            
        Returns:
            风险归因结果
        """
        results = {
            'factor_risk_contributions': {},
            'marginal_risk_contributions': {},
            'component_risk_contributions': {},
            'risk_decomposition': {},
            'stress_test': {}
        }
        
        if portfolio_returns.empty or factor_returns.empty:
            return results
        
        # 对齐数据
        aligned_data = pd.concat([portfolio_returns, factor_returns], axis=1, join='inner')
        if aligned_data.empty:
            return results
        
        portfolio = aligned_data.iloc[:, 0]
        factors = aligned_data.iloc[:, 1:]
        
        try:
            # 1. 计算因子暴露
            model = LinearRegression()
            model.fit(factors, portfolio)
            factor_exposures = pd.Series(model.coef_, index=factors.columns)
            
            # 2. 计算风险贡献
            factor_cov = factors.cov()
            portfolio_variance = factor_exposures.T @ factor_cov @ factor_exposures
            portfolio_volatility = np.sqrt(portfolio_variance)
            
            # 边际风险贡献
            marginal_risk = factor_cov @ factor_exposures / portfolio_volatility
            
            # 成分风险贡献
            component_risk = factor_exposures * marginal_risk
            component_risk_pct = component_risk / portfolio_volatility * 100
            
            # 3. 整理结果
            for factor in factors.columns:
                results['factor_risk_contributions'][factor] = {
                    'exposure': factor_exposures[factor],
                    'marginal_risk_contribution': marginal_risk[factor],
                    'component_risk_contribution': component_risk[factor],
                    'risk_contribution_pct': component_risk_pct[factor]
                }
            
            # 4. 风险分解
            results['risk_decomposition'] = {
                'total_volatility': portfolio_volatility * np.sqrt(252),
                'factor_volatility': portfolio_volatility * np.sqrt(252),
                'idiosyncratic_volatility': np.std(portfolio - model.predict(factors)) * np.sqrt(252),
                'systematic_risk_pct': (portfolio_variance / np.var(portfolio)) * 100 if np.var(portfolio) > 0 else 0
            }
            
            # 5. 压力测试
            results['stress_test'] = self._perform_risk_stress_test(
                factor_exposures, factor_cov, confidence_level
            )
            
        except Exception as e:
            results['error'] = str(e)
        
        return results
    
    def _perform_risk_stress_test(self,
                                 factor_exposures: pd.Series,
                                 factor_cov: pd.DataFrame,
                                 confidence_level: float) -> Dict:
        """执行风险压力测试"""
        try:
            from scipy.stats import norm
            
            # 计算在险价值（VaR）
            portfolio_volatility = np.sqrt(factor_exposures.T @ factor_cov @ factor_exposures)
            z_score = norm.ppf(1 - confidence_level)
            var = abs(z_score * portfolio_volatility * np.sqrt(252))
            
            # 计算条件在险价值（CVaR）
            cvar = portfolio_volatility * np.sqrt(252) * norm.pdf(z_score) / (1 - confidence_level)
            
            # 因子压力场景
            stress_scenarios = {}
            for factor in factor_exposures.index:
                # 假设因子发生2个标准差的冲击
                factor_shock = 2 * np.sqrt(factor_cov.loc[factor, factor] * 252)
                portfolio_impact = abs(factor_exposures[factor] * factor_shock)
                
                stress_scenarios[factor] = {
                    'shock_size': factor_shock,
                    'portfolio_impact': portfolio_impact,
                    'impact_pct': portfolio_impact / (portfolio_volatility * np.sqrt(252)) * 100
                }
            
            return {
                'value_at_risk': var,
                'conditional_var': cvar,
                'confidence_level': confidence_level,
                'stress_scenarios': stress_scenarios,
                'worst_case_factor': max(stress_scenarios.items(), 
                                       key=lambda x: x[1]['portfolio_impact'])[0] if stress_scenarios else None
            }
        except:
            return {}
    
    def generate_attribution_report(self,
                                  performance_attribution: Dict,
                                  prediction_attribution: Dict,
                                  risk_attribution: Dict) -> Dict:
        """
        生成综合归因报告
        
        Args:
            performance_attribution: 绩效归因结果
            prediction_attribution: 预测归因结果
            risk_attribution: 风险归因结果
            
        Returns:
            综合归因报告
        """
        report = {
            'timestamp': datetime.now().isoformat(),
            'executive_summary': {},
            'detailed_analysis': {
                'performance': performance_attribution,
                'prediction': prediction_attribution,
                'risk': risk_attribution
            },
            'key_insights': [],
            'actionable_recommendations': []
        }
        
        # 生成执行摘要
        report['executive_summary'] = self._create_executive_summary(
            performance_attribution, prediction_attribution, risk_attribution
        )
        
        # 提取关键洞察
        report['key_insights'] = self._extract_key_insights(
            performance_attribution, prediction_attribution, risk_attribution
        )
        
        # 生成可操作建议
        report['actionable_recommendations'] = self._generate_recommendations(
            performance_attribution, prediction_attribution, risk_attribution
        )
        
        return report
    
    def _create_executive_summary(self,
                                 perf_attr: Dict,
                                 pred_attr: Dict,
                                 risk_attr: Dict) -> Dict:
        """创建执行摘要"""
        summary = {
            'performance_drivers': [],
            'key_risks': [],
            'model_characteristics': {}
        }
        
        # 绩效驱动因素
        perf_summary = perf_attr.get('summary', {})
        if 'main_drivers' in perf_summary:
            for driver in perf_summary['main_drivers'][:3]:
                summary['performance_drivers'].append(
                    f"{driver['factor']}: {driver['contribution']:.1f}%贡献"
                )
        
        # 关键风险
        risk_decomp = risk_attr.get('risk_decomposition', {})
        if 'total_volatility' in risk_decomp:
            summary['key_risks'].append(
                f"年化波动率: {risk_decomp['total_volatility']:.1%}"
            )
        
        stress_test = risk_attr.get('stress_test', {})
        if 'value_at_risk' in stress_test:
            summary['key_risks'].append(
                f"95% VaR: {stress_test['value_at_risk']:.1%}"
            )
        
        # 模型特征
        pred_summary = pred_attr.get('summary', {})
        if 'importance_concentration' in pred_summary:
            conc = pred_summary['importance_concentration']
            summary['model_characteristics']['feature_concentration'] = f"{conc:.1%}"
        
        if 'top_features' in pred_summary:
            summary['model_characteristics']['top_features'] = pred_summary['top_features']
        
        return summary
    
    def _extract_key_insights(self,
                            perf_attr: Dict,
                            pred_attr: Dict,
                            risk_attr: Dict) -> List[str]:
        """提取关键洞察"""
        insights = []
        
        # 从绩效归因提取
        perf_summary = perf_attr.get('summary', {})
        if 'strengths' in perf_summary:
            insights.extend(perf_summary['strengths'])
        
        if 'weaknesses' in perf_summary:
            insights.extend([f"需改进: {w}" for w in perf_summary['weaknesses']])
        
        # 从预测归因提取
        pred_summary = pred_attr.get('summary', {})
        if 'key_insights' in pred_summary:
            insights.extend(pred_summary['key_insights'])
        
        # 从风险归因提取
        risk_decomp = risk_attr.get('risk_decomposition', {})
        if 'systematic_risk_pct' in risk_decomp:
            sys_risk = risk_decomp['systematic_risk_pct']
            if sys_risk > 80:
                insights.append("风险主要来自系统性因素")
            elif sys_risk < 50:
                insights.append("风险主要来自特质性因素")
        
        return insights[:10]  # 限制为前10个洞察
    
    def _generate_recommendations(self,
                                perf_attr: Dict,
                                pred_attr: Dict,
                                risk_attr: Dict) -> List[Dict]:
        """生成建议"""
        recommendations = []
        
        # 基于绩效归因的建议
        perf_summary = perf_attr.get('summary', {})
        if 'recommendations' in perf_summary:
            for rec in perf_summary['recommendations'][:3]:
                recommendations.append({
                    'category': 'performance',
                    'recommendation': rec,
                    'priority': 'medium'
                })
        
        # 基于预测归因的建议
        pred_summary = pred_attr.get('summary', {})
        if pred_summary.get('importance_concentration', 0) > 0.8:
            recommendations.append({
                'category': 'model',
                'recommendation': '减少对少数特征的依赖，增加特征多样性',
                'priority': 'high'
            })
        
        # 基于风险归因的建议
        stress_test = risk_attr.get('stress_test', {})
        if 'worst_case_factor' in stress_test:
            worst_factor = stress_test['worst_case_factor']
            recommendations.append({
                'category': 'risk',
                'recommendation': f'对冲或减少对{f"{worst_factor}"}因子的暴露',
                'priority': 'high'
            })
        
        # 按优先级排序
        priority_order = {'high': 1, 'medium': 2, 'low': 3}
        recommendations.sort(key=lambda x: priority_order.get(x['priority'], 4))
        
        return recommendations
    
    def plot_attribution_analysis(self,
                                 attribution_results: Dict,
                                 save_path: Optional[str] = None):
        """
        绘制归因分析图表
        
        Args:
            attribution_results: 归因分析结果
            save_path: 保存路径（可选）
        """
        import matplotlib.pyplot as plt
        import seaborn as sns
        
        if not attribution_results:
            print("没有归因分析数据可绘制")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle('归因分析', fontsize=16)
        
        # 1. 因子贡献图
        ax1 = axes[0, 0]
        perf_attr = attribution_results.get('performance', {})
        if 'factor_attribution' in perf_attr and 'factor_contributions' in perf_attr['factor_attribution']:
            contributions = perf_attr['factor_attribution']['factor_contributions']
            
            factors = list(contributions.keys())[:8]  # 取前8个因子
            contrib_values = [contributions[f]['contribution_pct'] for f in factors]
            
            colors = ['green' if v > 0 else 'red' for v in contrib_values]
            bars = ax1.barh(factors, contrib_values, color=colors)
            ax1.axvline(x=0, color='black', linestyle='-', alpha=0.5)
            ax1.set_title('因子贡献 (%)')
            ax1.set_xlabel('贡献百分比')
            ax1.grid(True, alpha=0.3, axis='x')
        else:
            ax1.text(0.5, 0.5, '无因子贡献数据', ha='center', va='center')
        
        # 2. 特征重要性图
        ax2 = axes[0, 1]
        pred_attr = attribution_results.get('prediction', {})
        if 'global_importance' in pred_attr:
            importance = pred_attr['global_importance']
            
            # 取前10个特征
            top_features = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:10]
            features = [f[0] for f in top_features]
            values = [f[1] for f in top_features]
            
            bars = ax2.barh(features, values)
            ax2.set_title('特征重要性')
            ax2.set_xlabel('重要性分数')
            ax2.grid(True, alpha=0.3, axis='x')
        else:
            ax2.text(0.5, 0.5, '无特征重要性数据', ha='center', va='center')
        
        # 3. 风险贡献图
        ax3 = axes[1, 0]
        risk_attr = attribution_results.get('risk', {})
        if 'factor_risk_contributions' in risk_attr:
            risk_contrib = risk_attr['factor_risk_contributions']
            
            factors = list(risk_contrib.keys())[:8]
            risk_values = [risk_contrib[f]['risk_contribution_pct'] for f in factors]
            
            ax3.bar(factors, risk_values)
            ax3.set_title('风险贡献 (%)')
            ax3.set_xlabel('因子')
            ax3.set_ylabel('风险贡献百分比')
            ax3.tick_params(axis='x', rotation=45)
            ax3.grid(True, alpha=0.3, axis='y')
        else:
            ax3.text(0.5, 0.5, '无风险贡献数据', ha='center', va='center')
        
        # 4. 风险分解饼图
        ax4 = axes[1, 1]
        if 'risk_decomposition' in risk_attr:
            risk_decomp = risk_attr['risk_decomposition']
            
            if 'systematic_risk_pct' in risk_decomp:
                sys_risk = risk_decomp['systematic_risk_pct']
                idio_risk = 100 - sys_risk
                
                sizes = [sys_risk, idio_risk]
                labels = ['系统性风险', '特质性风险']
                colors = ['lightcoral', 'lightskyblue']
                
                ax4.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%')
                ax4.set_title('风险分解')
            else:
                ax4.text(0.5, 0.5, '无风险分解数据', ha='center', va='center')
        else:
            ax4.text(0.5, 0.5, '无风险分解数据', ha='center', va='center')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"图表已保存至: {save_path}")
        
        plt.show()
