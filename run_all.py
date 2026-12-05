from cases import ai_tutor, payback, lesson_anomalies, promo_holdout

if __name__ == '__main__':
    for module in [ai_tutor, payback, lesson_anomalies, promo_holdout]:
        module.run()
        print(module.__name__ + ': outputs regenerated')
